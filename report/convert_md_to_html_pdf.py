"""
Convert Markdown to HTML (PDF-ready)
User can then open HTML in browser and print to PDF
"""
import markdown
from pathlib import Path

def convert_md_to_html(md_file, html_file):
    """
    Convert markdown file to print-ready HTML

    Args:
        md_file: Path to markdown file
        html_file: Path to output HTML file
    """
    # Read markdown file
    with open(md_file, 'r', encoding='utf-8') as f:
        md_content = f.read()

    # Convert markdown to HTML
    html_body = markdown.markdown(
        md_content,
        extensions=['tables', 'fenced_code', 'codehilite']
    )

    # Create complete HTML with print-optimized CSS
    html_complete = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>DLMP Probabilistic Forecasting System - Technical Summary</title>
    <style>
        /* Screen and Print Styles */
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}

        body {{
            font-family: 'Times New Roman', 'SimSun', serif;
            font-size: 11pt;
            line-height: 1.6;
            color: #000;
            background-color: #fff;
            max-width: 210mm;
            margin: 0 auto;
            padding: 20mm;
        }}

        h1 {{
            font-size: 20pt;
            font-weight: bold;
            color: #1a1a1a;
            margin-top: 24pt;
            margin-bottom: 12pt;
            border-bottom: 2pt solid #000;
            padding-bottom: 6pt;
            page-break-after: avoid;
        }}

        h2 {{
            font-size: 16pt;
            font-weight: bold;
            color: #1a1a1a;
            margin-top: 20pt;
            margin-bottom: 10pt;
            border-bottom: 1pt solid #666;
            padding-bottom: 4pt;
            page-break-after: avoid;
        }}

        h3 {{
            font-size: 13pt;
            font-weight: bold;
            color: #333;
            margin-top: 16pt;
            margin-bottom: 8pt;
            page-break-after: avoid;
        }}

        p {{
            margin: 8pt 0;
            text-align: justify;
        }}

        strong {{
            font-weight: bold;
            color: #000;
        }}

        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 12pt 0;
            font-size: 10pt;
            page-break-inside: avoid;
        }}

        th {{
            background-color: #333;
            color: white;
            padding: 8pt;
            text-align: left;
            font-weight: bold;
            border: 1pt solid #000;
        }}

        td {{
            border: 1pt solid #666;
            padding: 6pt;
            text-align: left;
        }}

        tr:nth-child(even) {{
            background-color: #f5f5f5;
        }}

        code {{
            font-family: 'Courier New', 'Consolas', monospace;
            background-color: #f0f0f0;
            padding: 2pt 4pt;
            border-radius: 2pt;
            font-size: 10pt;
        }}

        pre {{
            background-color: #f8f8f8;
            border: 1pt solid #ddd;
            border-left: 3pt solid #333;
            padding: 10pt;
            overflow-x: auto;
            margin: 12pt 0;
            font-size: 9pt;
            page-break-inside: avoid;
        }}

        pre code {{
            background-color: transparent;
            padding: 0;
        }}

        ul, ol {{
            margin: 10pt 0;
            padding-left: 30pt;
        }}

        li {{
            margin: 6pt 0;
        }}

        hr {{
            border: none;
            border-top: 1pt solid #ccc;
            margin: 20pt 0;
            page-break-after: avoid;
        }}

        /* Print-specific styles */
        @media print {{
            body {{
                max-width: 100%;
                padding: 0;
            }}

            h1, h2, h3 {{
                page-break-after: avoid;
            }}

            table, pre, ul, ol {{
                page-break-inside: avoid;
            }}

            @page {{
                size: A4;
                margin: 20mm;
            }}
        }}

        /* First page header */
        .report-header {{
            text-align: center;
            margin-bottom: 20pt;
            page-break-after: avoid;
        }}

        .report-header p {{
            margin: 4pt 0;
            font-size: 12pt;
        }}
    </style>
</head>
<body>
{html_body}
</body>
</html>
"""

    # Write HTML file
    with open(html_file, 'w', encoding='utf-8') as f:
        f.write(html_complete)

    print(f"HTML file created: {html_file}")
    print("\nTo create PDF:")
    print("1. Open the HTML file in your browser (Chrome, Edge, or Firefox)")
    print("2. Press Ctrl+P (or Cmd+P on Mac)")
    print("3. Select 'Save as PDF' as the destination")
    print("4. Click 'Save'")

if __name__ == "__main__":
    md_file = Path(__file__).parent / "report_v1_simplified.md"
    html_file = Path(__file__).parent / "report_v1_simplified.html"

    convert_md_to_html(md_file, html_file)
