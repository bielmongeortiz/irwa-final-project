import os
import sys
from json import JSONEncoder

import httpagentparser  # for getting the user agent as json
import markdown
from flask import Flask, abort, redirect, render_template, session, url_for
from flask import request
from markupsafe import Markup, escape

from myapp.analytics.analytics_data import AnalyticsData, ClickedDoc
from myapp.search.load_corpus import load_corpus
from myapp.search.objects import Document, StatsDocument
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

# load documents corpus into memory.
full_path = os.path.realpath(__file__)
path, filename = os.path.split(full_path)
file_path = path + "/" + os.getenv("DATA_FILE_PATH")
corpus = load_corpus(file_path)
# instantiate our search engine
search_engine = SearchEngine(corpus)
# Log first element of corpus to verify it loaded correctly:
print("\nCorpus is loaded... \n First element:\n", list(corpus.values())[0])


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

    search_id = analytics_data.save_query_terms(search_query)

    results, info = search_engine.search(search_query, search_id, corpus)

    # generate RAG response based on user query and retrieved results
    # without results there is nothing to summarise, so the LLM is not called
    rag_response = None
    if results:
        rag_response = rag_generator.generate_response(search_query, results, info)
        print("RAG response:", rag_response)
        # the LLM answers in markdown: escape it first, so the model cannot inject HTML, and convert it to HTML
        rag_response = Markup(markdown.markdown(str(escape(rag_response))))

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
    search_id = request.args.get("search_id")
    print("click in id={} from search_id={}".format(clicked_doc_id, search_id))

    if clicked_doc_id not in corpus:
        abort(404)
    doc: Document = corpus[clicked_doc_id]
    # same cleaning as in Part 1: derive the missing discount and remove the "Seller changed" artifact
    doc = doc.model_copy(update={"discount": compute_discount(doc), "seller": clean_seller(doc.seller)})

    # store data in statistics table 1
    if clicked_doc_id in analytics_data.fact_clicks.keys():
        analytics_data.fact_clicks[clicked_doc_id] += 1
    else:
        analytics_data.fact_clicks[clicked_doc_id] = 1

    print("fact_clicks count for id={} is {}".format(clicked_doc_id, analytics_data.fact_clicks[clicked_doc_id]))
    print(analytics_data.fact_clicks)
    # link back to the results of the last query; /search also accepts GET for this
    search_query = session.get('last_search_query')
    back_url = url_for('search_form_post', **{'search-query': search_query}) if search_id and search_query else None
    return render_template('doc_details.html', doc=doc, page_title=doc.title,
                           search_query=search_query, back_url=back_url)


@app.route('/stats', methods=['GET'])
def stats():
    """
    Show simple statistics example. ### Replace with yourdashboard ###
    :return:
    """

    docs = []
    for doc_id in analytics_data.fact_clicks:
        row: Document = corpus[doc_id]
        count = analytics_data.fact_clicks[doc_id]
        doc = StatsDocument(pid=row.pid, title=row.title, description=row.description, url=row.url, count=count)
        docs.append(doc)
    
    # simulate sort by ranking
    docs.sort(key=lambda doc: doc.count, reverse=True)
    return render_template('stats.html', clicks_data=docs)


@app.route('/dashboard', methods=['GET'])
def dashboard():
    visited_docs = []
    for doc_id in analytics_data.fact_clicks.keys():
        d: Document = corpus[doc_id]
        doc = ClickedDoc(doc_id, d.description, analytics_data.fact_clicks[doc_id])
        visited_docs.append(doc)

    # simulate sort by ranking
    visited_docs.sort(key=lambda doc: doc.counter, reverse=True)

    for doc in visited_docs: print(doc)
    return render_template('dashboard.html', visited_docs=visited_docs)


# New route added for generating an examples of basic Altair plot (used for dashboard)
@app.route('/plot_number_of_views', methods=['GET'])
def plot_number_of_views():
    return analytics_data.plot_number_of_views()


if __name__ == "__main__":
    app.run(port=8088, host="0.0.0.0", threaded=False, debug=os.getenv("DEBUG"))
