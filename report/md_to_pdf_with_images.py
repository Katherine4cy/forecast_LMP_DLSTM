"""
Convert Markdown to HTML with embedded images (base64)
Then user can print to PDF from browser
"""
import markdown
from pathlib import Path
import base64
import re

def image_to_base64(image_path):
    """Convert image to base64 string"""
    with open(image_path, 'rb') as f:
        return base64.b64encode(f.read()).decode('utf-8')

def convert_md_to_html_with_images(md_file, html_file):
    """
    Convert markdown file to HTML with embedded images

    Args:
        md_file: Path to markdown file
        html_file: Path to output HTML file
    """
    md_path = Path(md_file)

    # Read markdown file
    with open(md_file, 'r', encoding='utf-8') as f:
        md_content = f.read()

    # Find all image references and convert to base64
    # Pattern: ![alt text](../results/figures/image.png)
    def replace_image(match):
        alt_text = match.group(1)
        rel_path = match.group(2)

        # Convert relative path to absolute
        img_path = (md_path.parent / rel_path).resolve()

        if img_path.exists():
            # Get image format
            ext = img_path.suffix.lower()
            mime_type = {
                '.png': 'image/png',
                '.jpg': 'image/jpeg',
                '.jpeg': 'image/jpeg',
                '.gif': 'image/gif'
            }.get(ext, 'image/png')

            # Convert to base64
            img_base64 = image_to_base64(img_path)

            # Return img tag with embedded data
            return f'<img src="data:{mime_type};base64,{img_base64}" alt="{alt_text}" style="max-width: 100%; height: auto; display: block; margin: 20px auto;">'
        else:
            return f'<p style="color: red;">[Image not found: {rel_path}]</p>'

    # Replace image references
    md_with_embedded = re.sub(
        r'!\[(.*?)\]\((.*?)\)',
        replace_image,
        md_content
    )

    # Convert markdown to HTML
    html_body = markdown.markdown(
        md_with_embedded,
        extensions=['tables', 'fenced_code', 'codehilite']
    )

    # Create complete HTML
    html_complete = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>DLMP Probabilistic Forecasting System - Technical Summary</title>
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}

        body {{
            font-family: 'Arial', 'Helvetica', sans-serif;
            font-size: 11pt;
            line-height: 1.6;
            color: #000;
            background-color: #fff;
            max-width: 210mm;
            margin: 0 auto;
            padding: 15mm;
        }}

        h1 {{
            font-size: 22pt;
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
            background-color: #2c3e50;
            color: white;
            padding: 10pt;
            text-align: left;
            font-weight: bold;
            border: 1pt solid #000;
        }}

        td {{
            border: 1pt solid #999;
            padding: 8pt;
            text-align: left;
        }}

        tr:nth-child(even) {{
            background-color: #f9f9f9;
        }}

        code {{
            font-family: 'Courier New', 'Consolas', monospace;
            background-color: #f4f4f4;
            padding: 2pt 5pt;
            border-radius: 3pt;
            font-size: 10pt;
            color: #c7254e;
        }}

        pre {{
            background-color: #f8f8f8;
            border: 1pt solid #ddd;
            border-left: 4pt solid #2c3e50;
            padding: 12pt;
            overflow-x: auto;
            margin: 12pt 0;
            font-size: 10pt;
            line-height: 1.5;
            page-break-inside: avoid;
        }}

        pre code {{
            background-color: transparent;
            padding: 0;
            color: #333;
        }}

        ul, ol {{
            margin: 10pt 0;
            padding-left: 25pt;
        }}

        li {{
            margin: 5pt 0;
        }}

        hr {{
            border: none;
            border-top: 1pt solid #ccc;
            margin: 20pt 0;
        }}

        img {{
            max-width: 100%;
            height: auto;
            display: block;
            margin: 15pt auto;
            border: 1pt solid #ddd;
            padding: 5pt;
            background: white;
            page-break-inside: avoid;
        }}

        /* Print-specific styles */
        @media print {{
            body {{
                max-width: 100%;
                padding: 10mm;
            }}

            h1, h2, h3 {{
                page-break-after: avoid;
            }}

            table, pre, ul, ol, img {{
                page-break-inside: avoid;
            }}

            @page {{
                size: A4;
                margin: 15mm;
            }}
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

    print(f"HTML file created successfully: {html_file}")
    print(f"File size: {html_file.stat().st_size / 1024:.1f} KB")
    print("\nImages embedded as base64 data")
    print("\nTo create PDF:")
    print("1. Open the HTML file in your browser")
    print("2. Press Ctrl+P")
    print("3. Choose 'Save as PDF'")
    print("4. Adjust margins if needed (recommended: 10-15mm)")
    print("5. Save the PDF")

if __name__ == "__main__":
    md_file = Path(__file__).parent / "report_v1_simplified.md"
    html_file = Path(__file__).parent / "report_v1_simplified.html"

    print(f"Converting {md_file.name} to HTML with embedded images...")
    convert_md_to_html_with_images(md_file, html_file)
    print("\nDone!")
