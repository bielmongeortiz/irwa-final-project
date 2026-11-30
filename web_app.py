import os
import sys
import uuid
from json import JSONEncoder

import httpagentparser  # for getting the user agent as json
import markdown
from flask import Flask, abort, redirect, render_template, session, url_for
from flask import request
from markupsafe import Markup, escape

from myapp.analytics.analytics_data import AnalyticsData
from myapp.search.load_corpus import load_corpus
from myapp.search.objects import Document
from myapp.search.preprocessing import clean_seller, compute_discount
from myapp.search.search_engine import SearchEngine
from myapp.generation.rag import ImprovedRAGGenerator
from dotenv import load_dotenv
load_dotenv()  # take environment variables from .env

# the log prints queries, titles and LLM answers; on Windows the console may not be UTF-8,
# and a character such as '‑' in the LLM answer would make print() raise and break the request
if hasattr(sys.stdout, "reconfigure"):  # some IDEs replace stdout with an object without it
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


# *** for using method to_json in objects ***
def _default(self, obj):
    return getattr(obj.__class__, "to_json", _default.default)(obj)
_default.default = JSONEncoder().default
JSONEncoder.default = _default
# end lines ***for using method to_json in objects ***


# instantiate the Flask application
app = Flask(__name__)

# random 'secret_key' is used for persisting data in secure cookie
app.secret_key = os.getenv("SECRET_KEY")
# open browser dev tool to see the cookies
app.session_cookie_name = os.getenv("SESSION_COOKIE_NAME")
# instantiate our in memory persistence
analytics_data = AnalyticsData()
# instantiate RAG generator (improved version: product metadata and partial-match information)
rag_generator = ImprovedRAGGenerator()
# results page of each search (search_id -> results, info, RAG answer), reused by the "back to the results" link
search_cache = {}

# load documents corpus into memory.
full_path = os.path.realpath(__file__)
path, filename = os.path.split(full_path)
file_path = path + "/" + os.getenv("DATA_FILE_PATH")
corpus = load_corpus(file_path)
# instantiate our search engine
search_engine = SearchEngine(corpus)
# Log first element of corpus to verify it loaded correctly:
print("\nCorpus is loaded... \n First element:\n", list(corpus.values())[0])


@app.before_request
def track_request():
    """
    Web analytics: store every page request before Flask answers it.
    The static files (css, images) and the dashboard itself are not tracked.
    The session cookie gets a random id the first time, to know which requests come from the same visitor.
    """
    if request.endpoint in (None, "static", "dashboard"):
        return
    if "sid" not in session:
        session["sid"] = uuid.uuid4().hex
    analytics_data.save_request(session["sid"], request.headers.get("User-Agent", ""), request.remote_addr,
                                request.path, request.method)


# Home URL "/"
@app.route('/')
def index():
    print("starting home url /...")

    # flask server creates a session by persisting a cookie in the user's browser.
    # the 'session' object keeps data between multiple requests. Example:
    session['some_var'] = "Some value that is kept in session"

    user_agent = request.headers.get('User-Agent')
    print("Raw user browser:", user_agent)

    user_ip = request.remote_addr
    agent = httpagentparser.detect(user_agent)

    print("Remote IP: {} - JSON user browser {}".format(user_ip, agent))
    print(session)
    return render_template('index.html', page_title="Welcome")


@app.route('/search', methods=['GET', 'POST'])
def search_form_post():
    # POST comes from the search form; GET from the "back to the results" link of the details page
    if request.method == 'POST':
        search_query = request.form['search-query']
    else:
        search_query = request.args.get('search-query', '')
    if not search_query.strip():
        return redirect(url_for('index'))

    session['last_search_query'] = search_query

    # the "back to the results" link sends the id of the search it repeats, so it is not stored as a new search
    search_id = request.args.get('search_id', type=int)
    if search_id is None:
        search_id = analytics_data.save_query(session["sid"], search_query)

    if search_id in search_cache:
        # back to the results: show the same page again without searching nor calling the LLM again
        results, info, rag_response = search_cache[search_id]
    else:
        results, info = search_engine.search(search_query, search_id, corpus)

        # generate RAG response based on user query and retrieved results
        # without results there is nothing to summarise, so the LLM is not called
        rag_response = None
        if results:
            rag_response = rag_generator.generate_response(search_query, results, info)
            print("RAG response:", rag_response)
            # the LLM answers in markdown: escape it first, so the model cannot inject HTML, and convert it to HTML
            rag_response = Markup(markdown.markdown(str(escape(rag_response))))
        search_cache[search_id] = (results, info, rag_response)

    found_count = info["total"]
    session['last_found_count'] = found_count

    print(session)

    return render_template('results.html', results_list=results, page_title="Results", found_counter=found_count, rag_response=rag_response,
                           search_query=search_query, info=info)


@app.route('/doc_details', methods=['GET'])
def doc_details():
    """
    Show the whole information of a product of the corpus.
    The results page links here with the pid of the product and the search_id of the search it comes from.
    """
    print("doc details session: ")
    print(session)

    # get the query string parameters from request
    clicked_doc_id = request.args.get("pid")
    search_id = request.args.get("search_id", type=int)
    rank = request.args.get("rank", type=int)
    print("click in id={} from search_id={} at rank {}".format(clicked_doc_id, search_id, rank))

    if clicked_doc_id not in corpus:
        abort(404)
    doc: Document = corpus[clicked_doc_id]
    # same cleaning as in Part 1: derive the missing discount and remove the "Seller changed" artifact
    doc = doc.model_copy(update={"discount": compute_discount(doc), "seller": clean_seller(doc.seller)})

    # web analytics: a click on a result of a search (opening a product without a search is not a click)
    if search_id is not None:
        analytics_data.save_click(session["sid"], search_id, clicked_doc_id, doc.title, rank)

    # link back to the results of the last query; /search also accepts GET for this
    search_query = session.get('last_search_query')
    back_url = None
    if search_id and search_query:
        back_url = url_for('search_form_post', **{'search-query': search_query, 'search_id': search_id})
    return render_template('doc_details.html', doc=doc, page_title=doc.title,
                           search_query=search_query, back_url=back_url)


@app.route('/dashboard', methods=['GET'])
def dashboard():
    """Web analytics dashboard: key indicators and charts computed from the data stored in memory."""
    return render_template('dashboard.html', page_title="Dashboard",
                           kpis=analytics_data.kpis(), charts=analytics_data.charts())


if __name__ == "__main__":
    app.run(port=8088, host="0.0.0.0", threaded=False, debug=os.getenv("DEBUG"))
