from pathlib import Path
import webbrowser
import html


DATA_DIR = Path("data")
RESULTS_HTML_FILE = DATA_DIR / "search_results.html"


def create_results_page(query: str, results: list[dict]) -> None:

    DATA_DIR.mkdir(exist_ok=True)

    result_cards = ""

    for index, result in enumerate(results, start=1):
        image_path = Path(result["path"]).resolve()
        score = result["score"]

        if image_path.exists():
            image_uri = image_path.as_uri()
        else:
            image_uri = ""

        escaped_path = html.escape(str(image_path))
        escaped_query = html.escape(query)

        result_cards += f"""
        <div class="card">
            <h3>Result #{index}</h3>
            <img src="{image_uri}" alt="{escaped_path}">
            <p><strong>Score:</strong> {score:.4f}</p>
            <p class="path">{escaped_path}</p>
        </div>
        """

    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="UTF-8">
        <title>Search Results</title>

        <style>
            body {{
                font-family: Arial, sans-serif;
                background: #f5f5f5;
                margin: 30px;
            }}

            h1 {{
                margin-bottom: 5px;
            }}

            .query {{
                margin-bottom: 25px;
                color: #555;
            }}

            .grid {{
                display: grid;
                grid-template-columns: repeat(auto-fill, minmax(260px, 1fr));
                gap: 20px;
            }}

            .card {{
                background: white;
                padding: 15px;
                border-radius: 12px;
                box-shadow: 0 2px 8px rgba(0, 0, 0, 0.12);
            }}

            .card img {{
                width: 100%;
                height: 220px;
                object-fit: cover;
                border-radius: 8px;
                background: #ddd;
            }}

            .path {{
                font-size: 12px;
                color: #666;
                word-break: break-all;
            }}
        </style>
    </head>

    <body>
        <h1>Smart Photo Search Results</h1>
        <p class="query">Query: <strong>{html.escape(query)}</strong></p>

        <div class="grid">
            {result_cards}
        </div>
    </body>
    </html>
    """

    with open(RESULTS_HTML_FILE, "w", encoding="utf-8") as file:
        file.write(html_content)

    webbrowser.open(RESULTS_HTML_FILE.resolve().as_uri())

    print(f"Results page created: {RESULTS_HTML_FILE}")
