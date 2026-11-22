"""Small synthetic PDFs with known structure, shared by the structure / linking tests."""

from __future__ import annotations

from pathlib import Path

import cv2
import pymupdf

from backend.ingestion.Visualizing import _synthetic_photo

BODY = 10
LONG = (
    "This paragraph explains {topic} in some detail so that it is clearly body text and not a "
    "heading. It keeps going for several sentences to look like real prose in a document. "
)


def _body(page, y0: float, topic: str, repeat: int = 2, x0: float = 60, x1: float = 550, height: float = 90) -> float:
    page.insert_textbox(pymupdf.Rect(x0, y0, x1, y0 + height), (LONG.format(topic=topic)) * repeat, fontsize=BODY, fontname="helv")
    return y0 + height + 6


def _heading(page, y: float, text: str, size: float = 16, x: float = 60) -> float:
    page.insert_text((x, y + size), text, fontsize=size, fontname="hebo")
    return y + size + 10


def _furniture(page, number: int) -> None:
    page.insert_text((60, 28), "Running Title of the Book", fontsize=8, fontname="helv")
    page.insert_text((300, 780), str(number), fontsize=8, fontname="helv")


def make_book(path: Path, outline: bool = False) -> Path:
    """Numbered headings: 1 Introduction (1.1, 1.2), 2 Methods (2.1) over two pages."""
    doc = pymupdf.open()
    p1 = doc.new_page(width=612, height=792)
    _furniture(p1, 1)
    y = _heading(p1, 60, "1 Introduction", 18)
    y = _body(p1, y, "glaciers and meltwater hydrology")
    y = _heading(p1, y + 4, "1.1 Background", 13)
    y = _body(p1, y, "the history of ice core sampling")
    y = _heading(p1, y + 4, "1.2 Goals", 13)
    y = _body(p1, y, "the research goals and hypotheses")
    p2 = doc.new_page(width=612, height=792)
    _furniture(p2, 2)
    y = _heading(p2, 60, "2 Methods", 18)
    y = _body(p2, y, "the sampling methods and calibration")
    y = _heading(p2, y + 4, "2.1 Data", 13)
    y = _body(p2, y, "the measured temperature dataset")
    if outline:
        doc.set_toc([[1, "1 Introduction", 1], [2, "1.1 Background", 1], [2, "1.2 Goals", 1], [1, "2 Methods", 2], [2, "2.1 Data", 2]])
    doc.save(str(path))
    doc.close()
    return path


def make_plain(path: Path) -> Path:
    """Only body paragraphs: no headings at all."""
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    y = 60.0
    for topic in ("rivers and deltas", "coastal erosion", "wind patterns"):
        y = _body(page, y, topic)
    doc.save(str(path))
    doc.close()
    return path


def make_two_column(path: Path) -> Path:
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((200, 60), "A Two Column Paper Title", fontsize=20, fontname="hebo")
    # left column
    y = _heading(page, 100, "I. LEFTSECTION", 12, x=50)
    y = _body(page, y, "the left column topic", 2, 50, 295, 200)
    y = _heading(page, y + 4, "II. SECONDLEFT", 12, x=50)
    _body(page, y, "more left column topic", 2, 50, 295, 200)
    # right column
    y = _heading(page, 100, "III. RIGHTSECTION", 12, x=320)
    _body(page, y, "the right column topic", 2, 320, 565, 200)
    doc.save(str(path))
    doc.close()
    return path


def make_figure_book(path: Path) -> Path:
    """Figure sits in '1 Introduction' but is only *discussed* (cited as Fig. 1) in '2 Results'.

    Nearest-text linking gets this wrong; reference-based linking gets it right.
    """
    jpg = cv2.imencode(".jpg", cv2.cvtColor(_synthetic_photo(), cv2.COLOR_RGB2BGR))[1].tobytes()
    doc = pymupdf.open()
    p1 = doc.new_page(width=612, height=792)
    _furniture(p1, 1)
    y = _heading(p1, 60, "1 Introduction", 18)
    y = _body(p1, y, "the general motivation of the study")
    p1.insert_image(pymupdf.Rect(150, y + 4, 150 + 300, y + 4 + 200), stream=jpg)
    p1.insert_text((150, y + 4 + 200 + 14), "Fig. 1. Glacier retreat photograph.", fontsize=9, fontname="helv")
    p2 = doc.new_page(width=612, height=792)
    _furniture(p2, 2)
    y = _heading(p2, 60, "2 Results", 18)
    p2.insert_textbox(
        pymupdf.Rect(60, y, 550, y + 120),
        "As shown in Fig. 1, the glacier front retreated markedly over the observation period. "
        "The retreat described in Fig. 1 is consistent with the temperature record. " * 2,
        fontsize=BODY, fontname="helv",
    )
    doc.save(str(path))
    doc.close()
    return path


def make_story_pdf(path: Path) -> Path:
    """A picture-book page: every printed LINE is its own text block (as in many real PDFs).

    The first picture sits under the paragraph about "her mother"; the second sits under the wolf.
    """
    jpg = cv2.imencode(".jpg", cv2.cvtColor(_synthetic_photo(), cv2.COLOR_RGB2BGR))[1].tobytes()
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((60, 60), "Little Red Riding Hood", fontsize=22, fontname="hebo")
    y = 95.0
    for line in (
        "Long long ago, in a small house near the forest, there lived a little girl with her mother.",
        "Her name was Little Red Riding Hood. One day, her mother said:",
        "Grandma is sick. Go to her house with this basket.",
    ):
        page.insert_text((60, y), line, fontsize=10, fontname="helv")
        y += 14
    page.insert_image(pymupdf.Rect(150, y + 10, 450, y + 190), stream=jpg)
    y += 220
    for line in (
        "In the forest she met a hungry Wolf.",
        "Where are you going said the Wolf and he ran to grandmother's house.",
    ):
        page.insert_text((60, y), line, fontsize=10, fontname="helv")
        y += 14
    page.insert_image(pymupdf.Rect(150, y + 10, 450, y + 190), stream=jpg)
    doc.save(str(path))
    doc.close()
    return path


def make_story_headings(path: Path) -> Path:
    """Centered, tightly spaced three-line title, sibling 'Part' headings, and a bold exclamation in the text."""
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    y = 60.0
    for text, x in (("Snow White", 230), ("and", 285), ("the Seven Dwarfs", 190)):
        page.insert_text((x, y + 32), text, fontsize=32, fontname="hebo")
        y += 26                                    # tighter than the font size: the lines overlap
    y = _body(page, y + 40, "the little princess and the mirror", 3)
    y = _heading(page, y + 10, "Part One", 17)
    y = _body(page, y, "the huntsman and the forest", 2)
    page.insert_text((60, y + 12), "Grandma looked so", fontsize=12, fontname="helv")
    page.insert_text((60, y + 26), "different!", fontsize=12, fontname="hebo")
    y = _heading(page, y + 60, "Part Two", 17)
    _body(page, y, "the little house and the dwarfs", 2)
    doc.save(str(path))
    doc.close()
    return path


def make_two_stories_pdf(path: Path) -> Path:
    """Two stories, one picture each.  The Snow White text *mentions* Little Red Riding Hood, so a
    word-matching search alone would show the princess for a question about Little Red Riding Hood."""
    jpg = cv2.imencode(".jpg", cv2.cvtColor(_synthetic_photo(), cv2.COLOR_RGB2BGR))[1].tobytes()
    doc = pymupdf.open()
    for title, lines in (
        ("Little Red Riding Hood", ("A little girl walked through the forest to her grandmother's house.", "She carried a basket of bread.")),
        ("Snow White and the Seven Dwarfs", ("Snow White was as lovely as Little Red Riding Hood in her blue dress.", "She lived in a palace with the Queen.")),
    ):
        page = doc.new_page(width=612, height=792)
        page.insert_text((60, 60), title, fontsize=22, fontname="hebo")
        y = 95.0
        for line in lines:
            page.insert_text((60, y), line, fontsize=10, fontname="helv")
            y += 14
        page.insert_image(pymupdf.Rect(150, y + 10, 450, y + 190), stream=jpg)
    doc.save(str(path))
    doc.close()
    return path


def make_picture_book_spreads(path: Path) -> Path:
    """Landscape spreads like a printed picture book: a tall illustration on the left page, the story title
    and text on the right page.  Story 1 = Little Red Riding Hood (girl picture), story 2 = Snow White."""
    jpg = cv2.imencode(".jpg", cv2.cvtColor(_synthetic_photo(), cv2.COLOR_RGB2BGR))[1].tobytes()
    doc = pymupdf.open()
    for title, lines in (
        ("Little Red Riding Hood", ("A little girl lived near the forest with her mother.", "She wore a red hooded cloak every day.")),
        ("Snow White and the Seven Dwarfs", ("Once upon a time there was a little princess.", "She was called Snow White.")),
    ):
        page = doc.new_page(width=1224, height=792)
        page.insert_image(pymupdf.Rect(0, 0, 600, 792), stream=jpg)               # left page: full-height picture
        page.insert_text((700, 200), title, fontsize=26, fontname="hebo")          # right page: title, then text
        y = 260.0
        for line in lines:
            page.insert_text((700, y), line, fontsize=11, fontname="helv")
            y += 16
    doc.save(str(path))
    doc.close()
    return path


def make_two_column_figure_before_heading(path: Path) -> Path:
    """Control: a SMALL figure at the bottom of the left column, a heading at the top of the right column."""
    jpg = cv2.imencode(".jpg", cv2.cvtColor(_synthetic_photo(), cv2.COLOR_RGB2BGR))[1].tobytes()
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    y = _heading(page, 60, "I. FIRST SECTION", 12, x=50)
    y = _body(page, y, "the first column topic", 2, 50, 295, 120)
    y = _body(page, y, "more first column text", 2, 50, 295, 120)
    page.insert_image(pymupdf.Rect(60, 420, 280, 560), stream=jpg)              # bottom of the left column
    y = _heading(page, 60, "II. SECOND SECTION", 12, x=320)
    y = _body(page, y, "the second column topic", 2, 320, 565, 120)
    _body(page, y, "more second column text", 2, 320, 565, 120)
    doc.save(str(path))
    doc.close()
    return path
