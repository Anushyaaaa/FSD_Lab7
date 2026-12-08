import os
import sys
import base64
import re
from pathlib import Path

def encode_image(img_path):
    if not os.path.exists(img_path):
        return ""
    with open(img_path, "rb") as f:
        data = f.read()
    ext = os.path.splitext(img_path)[1].lower().replace(".", "")
    mime = "image/png" if ext == "png" else "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(data).decode('utf-8')}"

def md_to_html(md_text, img_map):
    lines = md_text.split("\n")
    html_lines = []
    in_code = False
    code_lang = ""
    code_buffer = []
    in_table = False
    table_rows = []
    in_list = False

    def close_table():
        nonlocal in_table, table_rows
        if in_table and table_rows:
            html = '<div class="table-container"><table>\n'
            headers = [c.strip() for c in table_rows[0].strip("|").split("|")]
            html += "<thead><tr>" + "".join(f"<th>{inline_format(h)}</th>" for h in headers) + "</tr></thead>\n<tbody>\n"
            for row in table_rows[2:]:
                cols = [c.strip() for c in row.strip("|").split("|")]
                html += "<tr>" + "".join(f"<td>{inline_format(c)}</td>" for c in cols) + "</tr>\n"
            html += "</tbody></table></div>\n"
            table_rows = []
            in_table = False
            return html
        return ""

    def inline_format(text):
        text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        text = text.replace("&lt;br&gt;", "<br>").replace("&lt;br/&gt;", "<br/>")
        text = text.replace("&lt;p&gt;", "<p>").replace("&lt;/p&gt;", "</p>")
        text = text.replace("&lt;strong&gt;", "<strong>").replace("&lt;/strong&gt;", "</strong>")
        text = text.replace("&lt;em&gt;", "<em>").replace("&lt;/em&gt;", "</em>")

        def replace_img(match):
            alt, src = match.group(1), match.group(2)
            key = os.path.basename(src)
            b64 = img_map.get(key, src)
            return f'<figure class="report-figure"><img src="{b64}" alt="{alt}"/><figcaption>{alt}</figcaption></figure>'

        text = re.sub(r'!\[([^\]]*)\]\(([^)]+)\)', replace_img, text)
        text = re.sub(r'\*\*\*([^*]+)\*\*\*', r'<strong><em>\1</em></strong>', text)
        text = re.sub(r'\*\*([^*]+)\*\*', r'<strong>\1</strong>', text)
        text = re.sub(r'\*([^*]+)\*', r'<em>\1</em>', text)
        text = re.sub(r'_([^_]+)_', r'<em>\1</em>', text)
        text = re.sub(r'`([^`]+)`', r'<code>\1</code>', text)
        text = re.sub(r'\[([^\]]+)\]\(([^)]+)\)', r'<a href="\2">\1</a>', text)
        text = re.sub(r'\$\$([^\$]+)\$\$', r'<span class="math-display">\1</span>', text)
        text = re.sub(r'\$([^\$]+)\$', r'<span class="math-inline">\1</span>', text)

        return text

    i = 0
    while i < len(lines):
        line = lines[i]

        # Explicit page break tags from markdown: ignore them to let CSS handle chapter breaks cleanly
        if 'page-break-after: always' in line or 'page-break-before: always' in line:
            i += 1
            continue

        # Code block toggle
        if line.startswith("```"):
            if in_code:
                html_lines.append(f'<pre><code class="language-{code_lang}">' + "\n".join(code_buffer) + '</code></pre>\n')
                code_buffer = []
                in_code = False
            else:
                if in_table:
                    html_lines.append(close_table())
                if in_list:
                    html_lines.append("</ul>\n")
                    in_list = False
                in_code = True
                code_lang = line[3:].strip()
            i += 1
            continue

        if in_code:
            esc_line = line.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            code_buffer.append(esc_line)
            i += 1
            continue

        # Tables
        if line.strip().startswith("|") and line.strip().endswith("|"):
            if not in_table:
                in_table = True
                table_rows = []
            table_rows.append(line.strip())
            i += 1
            continue
        else:
            if in_table:
                html_lines.append(close_table())

        # Unordered Lists
        if line.strip().startswith("- ") or line.strip().startswith("* "):
            if not in_list:
                html_lines.append("<ul>\n")
                in_list = True
            item_text = line.strip()[2:].strip()
            html_lines.append(f"<li>{inline_format(item_text)}</li>\n")
            i += 1
            continue
        elif in_list and not (line.strip().startswith("- ") or line.strip().startswith("* ")):
            html_lines.append("</ul>\n")
            in_list = False

        # Headings
        if line.startswith("# "):
            title = line[2:].strip()
            # If it's a major chapter, use .chapter-title (which has page-break-before: always)
            if any(title.startswith(f"{num}.") for num in range(1, 10)) or title.startswith("Source Code") or title == "Table of Contents":
                html_lines.append(f'<h1 class="chapter-title">{inline_format(title)}</h1>\n')
            elif title == "PROJECT REPORT":
                html_lines.append(f'<div class="cover-header">PROJECT REPORT</div>\n')
            elif title == "NutriAI":
                html_lines.append(f'<h1 class="cover-title">NutriAI</h1>\n')
            else:
                html_lines.append(f'<h1 class="main-title">{inline_format(title)}</h1>\n')
            i += 1
            continue
        elif line.startswith("## "):
            title = line[3:].strip()
            if title == "Table of Contents":
                html_lines.append(f'<h1 class="chapter-title">Table of Contents</h1>\n')
            else:
                html_lines.append(f'<h2>{inline_format(title)}</h2>\n')
            i += 1
            continue
        elif line.startswith("### "):
            html_lines.append(f'<h3>{inline_format(line[4:].strip())}</h3>\n')
            i += 1
            continue
        elif line.startswith("#### "):
            html_lines.append(f'<h4>{inline_format(line[5:].strip())}</h4>\n')
            i += 1
            continue

        # Horizontal rules
        if line.strip() in ("---", "***", "___"):
            html_lines.append("<hr/>\n")
            i += 1
            continue

        # Blank line
        if not line.strip():
            i += 1
            continue

        # Regular Paragraph
        formatted = inline_format(line.strip())
        html_lines.append(f"<p>{formatted}</p>\n")
        i += 1

    if in_table:
        html_lines.append(close_table())
    if in_list:
        html_lines.append("</ul>\n")

    return "".join(html_lines)

def generate_report():
    report_dir = Path("/Users/adhisharavind/Documents/anushya/FSD/Lab7/report")
    md_file = report_dir / "PROJECT_REPORT.md"
    html_file = report_dir / "project_report.html"

    screenshots_dir = report_dir / "screenshots"
    img_map = {}
    for img_name in ["landing_page.png", "auth_modal.png", "dashboard_main.png", "dashboard_populated.png", "fastapi_docs.png"]:
        p = screenshots_dir / img_name
        if p.exists():
            img_map[img_name] = encode_image(str(p))

    with open(md_file, "r") as f:
        md_text = f.read()

    body_html = md_to_html(md_text, img_map)

    css = """
    @page {
        size: A4;
        margin: 18mm 16mm 18mm 16mm;
        @bottom-right {
            content: "Page " counter(page);
            font-family: 'Times New Roman', Georgia, serif;
            font-size: 8.5pt;
            color: #555;
        }
        @bottom-left {
            content: "NutriAI – Full-Stack Prototype (MAI412-2 CIA-III)";
            font-family: 'Times New Roman', Georgia, serif;
            font-size: 8pt;
            color: #777;
        }
    }

    body {
        font-family: 'Times New Roman', Georgia, 'Cambria', serif;
        font-size: 10.5pt;
        line-height: 1.45;
        color: #1a1a1a;
        background-color: #ffffff;
        margin: 0;
        padding: 0;
        text-align: justify;
    }

    /* Cover Page */
    .cover-header {
        font-family: 'Times New Roman', Georgia, serif;
        font-size: 16pt;
        font-weight: 700;
        text-align: center;
        letter-spacing: 0.15em;
        margin-top: 40px;
        margin-bottom: 25px;
        color: #333;
    }

    .cover-title {
        font-family: 'Times New Roman', Georgia, serif;
        font-size: 28pt;
        font-weight: 700;
        text-align: center;
        letter-spacing: 0.05em;
        margin-top: 10px;
        margin-bottom: 12px;
        color: #081c15;
    }

    h1.chapter-title {
        font-family: 'Times New Roman', Georgia, serif;
        font-size: 16pt;
        font-weight: 700;
        color: #081c15;
        border-bottom: 1.5px solid #2d6a4f;
        padding-bottom: 4pt;
        margin-top: 20pt;
        margin-bottom: 10pt;
        page-break-before: always;
        break-before: page;
    }

    /* First chapter does not need double break if cover page handles it */
    h1.chapter-title:first-of-type {
        page-break-before: always;
    }

    h2 {
        font-family: 'Times New Roman', Georgia, serif;
        font-size: 13pt;
        font-weight: 700;
        margin-top: 12pt;
        margin-bottom: 6pt;
        color: #081c15;
        border-bottom: 1px solid #e2e8f0;
        padding-bottom: 2pt;
    }

    h3 {
        font-family: 'Times New Roman', Georgia, serif;
        font-size: 11.5pt;
        font-weight: 600;
        margin-top: 10pt;
        margin-bottom: 4pt;
        color: #1b4332;
    }

    h4 {
        font-family: 'Times New Roman', Georgia, serif;
        font-size: 10.5pt;
        font-weight: 600;
        margin-top: 8pt;
        margin-bottom: 3pt;
        color: #2d6a4f;
    }

    p {
        margin-top: 0;
        margin-bottom: 7pt;
        text-indent: 1.2em;
    }

    p:has(img), p:has(strong):first-child, .cover-title + p {
        text-indent: 0;
    }

    ul, ol {
        margin-top: 2pt;
        margin-bottom: 8pt;
        padding-left: 22pt;
    }

    li {
        margin-bottom: 2.5pt;
    }

    hr {
        border: none;
        border-top: 1px solid #cbd5e1;
        margin: 14pt 0;
    }

    /* Tables */
    .table-container {
        width: 100%;
        margin: 8pt 0 10pt 0;
        page-break-inside: avoid;
    }

    table {
        width: 100%;
        border-collapse: collapse;
        font-size: 9pt;
        line-height: 1.3;
        margin-bottom: 4pt;
    }

    th, td {
        border: 1px solid #b0bec5;
        padding: 4.5pt 6pt;
        text-align: left;
        vertical-align: top;
    }

    th {
        background-color: #edf7ed;
        color: #081c15;
        font-weight: 700;
        text-transform: uppercase;
        font-size: 8pt;
        letter-spacing: 0.04em;
    }

    tr:nth-child(even) td {
        background-color: #f8faf9;
    }

    /* Code Blocks */
    pre {
        background-color: #f4f6f5;
        border: 1px solid #cfd8dc;
        border-left: 3px solid #2d6a4f;
        border-radius: 2px;
        padding: 6pt 8pt;
        font-family: 'SFMono-Regular', Consolas, 'Liberation Mono', Menlo, monospace;
        font-size: 7.5pt;
        line-height: 1.25;
        overflow-x: auto;
        white-space: pre-wrap;
        word-wrap: break-word;
        page-break-inside: avoid;
        margin: 8pt 0;
    }

    code {
        font-family: 'SFMono-Regular', Consolas, 'Liberation Mono', Menlo, monospace;
        font-size: 8.5pt;
        background-color: #eef2f0;
        padding: 0.5pt 2.5pt;
        border-radius: 2px;
        color: #1b4332;
    }

    /* Figures and Captions */
    .report-figure {
        margin: 8pt 0 10pt 0;
        text-align: center;
        page-break-inside: avoid;
    }

    .report-figure img {
        max-width: 88%;
        max-height: 250px;
        object-fit: contain;
        border: 1px solid #cbd5e1;
        box-shadow: 0 1px 4px rgba(0,0,0,0.06);
        border-radius: 3px;
    }

    figcaption {
        font-size: 8.5pt;
        font-style: italic;
        color: #495057;
        margin-top: 4pt;
        text-align: center;
    }

    /* Math */
    .math-inline {
        font-family: 'Times New Roman', Georgia, serif;
        font-style: italic;
        font-size: 10pt;
        color: #081c15;
    }

    .math-display {
        display: block;
        text-align: center;
        font-family: 'Times New Roman', Georgia, serif;
        font-style: italic;
        font-size: 10.5pt;
        margin: 6pt 0;
        color: #081c15;
    }

    a {
        color: #1b4332;
        text-decoration: none;
    }
    """

    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>NutriAI – CIA-III Project Report (ANUSHYA C, 2648508)</title>
    <style>
{css}
    </style>
</head>
<body>
{body_html}
</body>
</html>
"""

    with open(html_file, "w") as f:
        f.write(full_html)

    print(f"project_report.html re-generated successfully! ({len(full_html)} bytes)")

if __name__ == "__main__":
    generate_report()
