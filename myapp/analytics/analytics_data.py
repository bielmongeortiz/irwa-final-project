import math
from datetime import datetime

import altair as alt
import httpagentparser
import pandas as pd


class AnalyticsData:
    """
    In-memory storage of the web analytics, organised as a star schema:
    - sessions: one row per visitor session (browser, OS, device, IP, start time)
    - requests: one row per page requested
    - queries:  one row per search
    - clicks:   one row per click on a search result
    Requests, queries and clicks point to their session with session_id, and clicks point to their search
    with query_id. Everything is lost when the application stops.
    """

    def __init__(self):
        self.sessions = {}    # session_id -> session row
        self.requests = []
        self.queries = []
        self.clicks = []
        self.open_clicks = {}  # session_id -> last click of the session whose dwell time is not known yet

    def save_request(self, session_id: str, user_agent: str, ip: str, path: str, method: str) -> None:
        """
        Store a page request. The first request of a session also creates the session row.
        A request after a click on a result means the visitor left the product page, so it closes the dwell time.
        """
        now = datetime.now()
        if session_id not in self.sessions:
            agent = httpagentparser.detect(user_agent)
            self.sessions[session_id] = {
                "session_id": session_id,
                "start": now,
                "browser": agent.get("browser", {}).get("name", "Unknown"),
                "os": agent.get("os", {}).get("name", "Unknown"),
                "device": "Mobile" if "Mobi" in user_agent else "Computer",
                "ip": ip,
            }

        click = self.open_clicks.pop(session_id, None)
        if click:
            click["dwell_seconds"] = (now - click["time"]).total_seconds()

        self.requests.append({"session_id": session_id, "time": now, "method": method, "path": path})

    def save_query(self, session_id: str, text: str) -> int:
        """Store a search and return its id (1, 2, 3...), which the result links carry as search_id."""
        query_id = len(self.queries) + 1
        order = 1 + sum(1 for q in self.queries if q["session_id"] == session_id)
        self.queries.append({
            "query_id": query_id,
            "session_id": session_id,
            "time": datetime.now(),
            "text": text,
            "num_terms": len(text.split()),
            "order_in_session": order,  # 1 = first search of the session, 2 = second...
        })
        return query_id

    def save_click(self, session_id: str, query_id: int, pid: str, title: str, rank: int) -> None:
        """Store a click on a result. Its dwell time is filled by the next request of the same session."""
        click = {
            "session_id": session_id,
            "query_id": query_id,
            "time": datetime.now(),
            "pid": pid,
            "title": title,
            "rank": rank,  # position of the product in the results page (1 = first)
            "dwell_seconds": None,
        }
        self.clicks.append(click)
        self.open_clicks[session_id] = click

    def kpis(self) -> dict:
        """Key indicators shown at the top of the dashboard."""
        def average(values):
            return round(sum(values) / len(values), 1) if values else "-"

        return {
            "Sessions": len(self.sessions),
            "Page requests": len(self.requests),
            "Searches": len(self.queries),
            "Clicks on results": len(self.clicks),
            "Clicks per search": round(len(self.clicks) / len(self.queries), 2) if self.queries else "-",
            "Avg. terms per query": average([q["num_terms"] for q in self.queries]),
            "Avg. rank of clicked results": average([c["rank"] for c in self.clicks if c["rank"]]),
            "Avg. dwell time (s)": average([c["dwell_seconds"] for c in self.clicks if c["dwell_seconds"] is not None]),
        }

    def charts(self) -> list:
        """The dashboard charts: a title, an explanation and a Vega-Lite chart (only the ones with data)."""
        charts = [
            ("Top 10 queries",
             "The searches written most often (lower-cased): what the users are looking for.",
             bar_chart([q["text"].strip().lower() for q in self.queries], "query", top=10)),
            ("Top 10 clicked products",
             "The products opened most often from the results page.",
             bar_chart([f'{c["title"][:40]} ({c["pid"]})' for c in self.clicks], "product", top=10)),
            ("Clicks per rank position",
             "Position in the results page of the clicked products. Many clicks at the top mean the ranking puts "
             "the interesting products first; clicks far down mean the users had to scroll to find them.",
             bar_chart([c["rank"] for c in self.clicks if c["rank"]], "rank", ordered=True)),
            ("Number of terms per query",
             "How long the searches are. Short queries are usual on the web; long ones are more specific.",
             bar_chart([q["num_terms"] for q in self.queries], "terms", ordered=True)),
            ("Page requests per hour of the day",
             "When the website is used.",
             bar_chart([r["time"].hour for r in self.requests], "hour", ordered=True, all_values=range(24))),
            ("Browsers", "Browser of each session.",
             bar_chart([s["browser"] for s in self.sessions.values()], "browser")),
            ("Operating systems", "Operating system of each session.",
             bar_chart([s["os"] for s in self.sessions.values()], "os")),
            ("Devices", "Computer or mobile, for each session.",
             bar_chart([s["device"] for s in self.sessions.values()], "device")),
        ]
        return [{"title": title, "text": text, "spec": spec} for title, text, spec in charts if spec]


def bar_chart(values: list, label: str, top: int = None, ordered: bool = False, all_values=None):
    """
    Bar chart with how many times each value appears, as a Vega-Lite dictionary (None if there are no values).
    ordered=True is for numbers (rank, hour...): vertical bars in their natural order.
    Otherwise the values are categories: horizontal bars, the most frequent first.
    all_values: values to show even if they never appear (with 0), e.g. the 24 hours of the day.
    """
    if not values:
        return None
    counts = pd.Series(values).value_counts()
    if all_values is not None:
        counts = counts.reindex(all_values, fill_value=0)
    counts = counts.sort_index() if ordered else counts.head(top)
    df = counts.rename_axis(label).reset_index(name="count")
    top_count = int(counts.max())
    step = max(1, math.ceil(top_count / 10))
    count_axis = alt.Axis(values=list(range(0, top_count + 1, step)), format="d")
    if ordered:
        chart = alt.Chart(df).mark_bar().encode(x=f"{label}:O", y=alt.Y("count:Q", axis=count_axis),
                                                tooltip=[label, "count"])
    else:
        chart = alt.Chart(df).mark_bar().encode(x=alt.X("count:Q", axis=count_axis), y=alt.Y(f"{label}:N", sort="-x"),
                                                tooltip=[label, "count"])
    return chart.properties(width="container").to_dict()
