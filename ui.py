import dash
from dash import html, dcc, Input, Output, State
import dash_bootstrap_components as dbc

from src.pipeline import RAGPipeline

# Initialize RAG pipeline once (avoid reload per request)
rag = RAGPipeline()
rag.build("data/sample_docs.txt")

# Initialize Dash app
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])

app.layout = dbc.Container(
    [
        dbc.Row([dbc.Col(html.H2("RAG Q&A System"), className="mb-3")]),
        dbc.Row(
            [
                dbc.Col(
                    [
                        dcc.Input(
                            id="query-input",
                            type="text",
                            placeholder="Enter your question...",
                            style={"width": "100%", "padding": "10px"},
                        )
                    ]
                )
            ],
            className="mb-3",
        ),
        dbc.Row(
            [
                dbc.Col(
                    [
                        dbc.Button(
                            "Submit",
                            id="submit-btn",
                            color="primary"
                        )
                    ]
                )
            ],
            className="mb-3",
        ),
        dbc.Row(
            [
                dbc.Col(
                    [
                        html.H4("Answer"),
                        html.Div(
                            id="answer-output",
                            style={
                                "whiteSpace": "pre-wrap",
                                "border": "1px solid #ddd",
                                "padding": "10px",
                            },
                        ),
                    ]
                )
            ],
            className="mb-3",
        ),
        dbc.Row(
            [
                dbc.Col(
                    [
                        html.H4("Retrieved Context"),
                        html.Div(
                            id="context-output",
                            style={
                                "whiteSpace": "pre-wrap",
                                "border": "1px solid #ddd",
                                "padding": "10px",
                            },
                        ),
                    ]
                )
            ]
        ),
    ],
    fluid=True,
)


@app.callback(
    [Output("answer-output", "children"),
     Output("context-output", "children")],
    Input("submit-btn", "n_clicks"),
    State("query-input", "value"),
    prevent_initial_call=True,
)
def run_query(n_clicks, query):
    if not query:
        return "Please enter a query.", ""

    answer, context_chunks = rag.query(query)

    context_text = "\n\n".join([f"- {c}" for c in context_chunks])

    return answer, context_text


if __name__ == "__main__":
    app.run_server(debug=False)
