#!/usr/bin/env python3
"""
Download texts from Project Gutenberg and save clean versions.

Usage:
    python3 getfile.py <gutenberg_id_or_url> [output_filename]

Examples:
    python3 getfile.py 1497                    # Downloads Republic by Plato
    python3 getfile.py 1497 plato_republic.txt
    python3 getfile.py https://www.gutenberg.org/ebooks/1342  # Pride and Prejudice
"""

import sys
import os
import re
import ssl
import urllib.request
import urllib.error

FILES_DIR = 'files'


def get_gutenberg_id(input_str):
    """Extract Gutenberg ID from URL or return the ID directly."""
    # If it's just a number
    if input_str.isdigit():
        return input_str

    # Try to extract ID from URL
    match = re.search(r'/ebooks/(\d+)', input_str)
    if match:
        return match.group(1)

    match = re.search(r'/(\d+)', input_str)
    if match:
        return match.group(1)

    return None


def download_gutenberg_text(book_id):
    """Download text from Project Gutenberg."""
    # Try different URL formats
    urls = [
        f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt",
        f"https://www.gutenberg.org/files/{book_id}/{book_id}-0.txt",
        f"https://www.gutenberg.org/files/{book_id}/{book_id}.txt",
    ]

    # Need User-Agent header for Gutenberg
    headers = {'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)'}

    # SSL context for macOS
    ssl_context = ssl.create_default_context()
    ssl_context.check_hostname = False
    ssl_context.verify_mode = ssl.CERT_NONE

    for url in urls:
        try:
            print(f"Trying: {url}")
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=30, context=ssl_context) as response:
                content = response.read()
                # Try UTF-8 first, fall back to latin-1
                try:
                    text = content.decode('utf-8')
                except UnicodeDecodeError:
                    text = content.decode('latin-1')
                print(f"Downloaded from: {url}")
                return text
        except urllib.error.HTTPError as e:
            if e.code == 404:
                continue
            print(f"HTTP Error: {e.code}")
        except Exception as e:
            print(f"Error: {e}")
            continue

    return None


def extract_title(text):
    """Try to extract the title from Gutenberg header."""
    match = re.search(r'Title:\s*(.+)', text)
    if match:
        return match.group(1).strip()
    return None


def extract_author(text):
    """Try to extract the author from Gutenberg header."""
    match = re.search(r'Author:\s*(.+)', text)
    if match:
        return match.group(1).strip()
    return None


def clean_gutenberg_text(text):
    """Remove Project Gutenberg header and footer."""
    # Find start marker
    start_markers = [
        "*** START OF THE PROJECT GUTENBERG EBOOK",
        "*** START OF THIS PROJECT GUTENBERG EBOOK",
        "***START OF THE PROJECT GUTENBERG EBOOK",
        "*END*THE SMALL PRINT!",
    ]

    start_pos = 0
    for marker in start_markers:
        pos = text.find(marker)
        if pos != -1:
            # Find the end of the line with the marker
            end_of_line = text.find('\n', pos)
            if end_of_line != -1:
                start_pos = end_of_line + 1
                break

    # Find end marker
    end_markers = [
        "*** END OF THE PROJECT GUTENBERG EBOOK",
        "*** END OF THIS PROJECT GUTENBERG EBOOK",
        "***END OF THE PROJECT GUTENBERG EBOOK",
        "End of the Project Gutenberg EBook",
        "End of Project Gutenberg's",
    ]

    end_pos = len(text)
    for marker in end_markers:
        pos = text.find(marker)
        if pos != -1:
            end_pos = pos
            break

    # Extract the main text
    clean_text = text[start_pos:end_pos].strip()

    return clean_text


def make_filename(title, author):
    """Create a safe filename from title and author."""
    if title:
        # Clean the title for use as filename
        name = title.lower()
        name = re.sub(r'[^\w\s-]', '', name)
        name = re.sub(r'\s+', '_', name)
        name = name[:50]  # Limit length
        return f"{name}.txt"
    return None


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    input_str = sys.argv[1]
    output_name = sys.argv[2] if len(sys.argv) > 2 else None

    # Get Gutenberg ID
    book_id = get_gutenberg_id(input_str)
    if not book_id:
        print(f"Error: Could not extract Gutenberg ID from '{input_str}'")
        sys.exit(1)

    print(f"Gutenberg ID: {book_id}")

    # Download the text
    print("Downloading...")
    raw_text = download_gutenberg_text(book_id)

    if not raw_text:
        print(f"Error: Could not download book {book_id}")
        sys.exit(1)

    # Extract metadata before cleaning
    title = extract_title(raw_text)
    author = extract_author(raw_text)

    if title:
        print(f"Title: {title}")
    if author:
        print(f"Author: {author}")

    # Clean the text
    print("Removing Gutenberg header/footer...")
    clean_text = clean_gutenberg_text(raw_text)

    # Determine output filename
    if not output_name:
        output_name = make_filename(title, author)
    if not output_name:
        output_name = f"gutenberg_{book_id}.txt"

    # Ensure files directory exists
    if not os.path.exists(FILES_DIR):
        os.makedirs(FILES_DIR)

    # Save to files directory
    output_path = os.path.join(FILES_DIR, output_name)

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(clean_text)

    # Report stats
    raw_lines = len(raw_text.splitlines())
    clean_lines = len(clean_text.splitlines())
    removed_lines = raw_lines - clean_lines

    print(f"\nSaved to: {output_path}")
    print(f"Original: {raw_lines:,} lines")
    print(f"Cleaned:  {clean_lines:,} lines")
    print(f"Removed:  {removed_lines:,} lines of Gutenberg text")


if __name__ == '__main__':
    main()
