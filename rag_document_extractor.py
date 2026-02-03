"""
RAG Document Extractor
Extract text from PDFs and images using PaddleOCR with layout detection.
"""

import os
import json
import time
import base64
from io import BytesIO
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field

import click
import torch
import numpy as np
from PIL import Image
from dotenv import load_dotenv
from paddleocr import PaddleOCR, LayoutDetection
from transformers import LayoutLMv3ForTokenClassification
from langchain_anthropic import ChatAnthropic
from langchain.schema import HumanMessage

load_dotenv(override=True)


# Configuration
VLM_MODEL = "claude-sonnet-4-20250514"
OCR_LANG = "en"
MIN_CONFIDENCE = 0.5

# Test documents
TEST_DOCS = {
    "report": {"path": "report_original.png", "desc": "Business report with tables"},
    "invoice": {"path": "invoices/invoice.png", "desc": "Invoice document"},
    "pdf": {"path": "supermanscript.pdf", "desc": "Multi-page PDF"},
}

# VLM prompts for different content types
PROMPTS = {
    "table": """Extract this table as a Markdown table.
Include all headers and cell values exactly as shown.
Return ONLY the Markdown table, no explanations.""",

    "chart": """Describe this chart/graph:
- Chart type (bar, line, pie, etc.)
- Title and axis labels
- Key data points and values
- Overall trend
Be specific with numbers.""",

    "figure": """Describe this figure/diagram:
- What it shows
- Any labels or text
- Key elements and their relationships""",

    "form": """Extract all fields from this form:
- Field Label: Value
- For checkboxes: ☑ or ☐
- Note empty fields as [Empty]""",

    "mixed": """Extract all content from this region.
- Text: extract verbatim
- Tables: convert to Markdown
- Keep the natural reading order"""
}

# Map layout labels to our types
LAYOUT_MAP = {
    "table": "table", "chart": "chart", "graph": "chart",
    "figure": "figure", "image": "figure", "diagram": "figure",
    "form": "form", "text": "text", "paragraph": "text",
    "title": "title", "header": "title", "list": "list"
}


# Data classes
@dataclass
class BoundingBox:
    left: float
    top: float
    right: float
    bottom: float
    
    def to_dict(self):
        return {"left": self.left, "top": self.top, "right": self.right, "bottom": self.bottom}
    
    @classmethod
    def from_pixels(cls, x1, y1, x2, y2, w, h):
        return cls(x1/w, y1/h, x2/w, y2/h)


@dataclass
class Chunk:
    chunk_id: str
    content: str
    chunk_type: str
    bbox: BoundingBox
    page: int
    reading_order: int = 0
    confidence: float = 1.0
    metadata: dict = field(default_factory=dict)
    
    def to_dict(self):
        return {
            "chunk_id": self.chunk_id,
            "content": self.content,
            "chunk_type": self.chunk_type,
            "bbox": self.bbox.to_dict(),
            "page": self.page,
            "reading_order": self.reading_order,
            "confidence": self.confidence,
            "metadata": self.metadata
        }


@dataclass
class Page:
    page_number: int
    markdown: str
    chunks: list
    width: int = 0
    height: int = 0


@dataclass
class Document:
    pages: list
    source_path: str
    total_pages: int
    extraction_time_ms: int = 0
    
    def get_all_chunks(self):
        return [c for p in self.pages for c in p.chunks]
    
    def get_markdown(self):
        parts = [f"# Page {p.page_number}\n\n{p.markdown}" for p in self.pages]
        return "\n\n---\n\n".join(parts)
    
    def save(self, output_dir):
        """Save extraction results to directory."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        
        # Save JSON
        data = {
            "source_path": self.source_path,
            "total_pages": self.total_pages,
            "extraction_time_ms": self.extraction_time_ms,
            "pages": [{"page_number": p.page_number, "markdown": p.markdown, 
                      "chunks": [c.to_dict() for c in p.chunks]} for p in self.pages]
        }
        with open(out / "extraction_result.json", "w") as f:
            json.dump(data, f, indent=2)
        
        # Save markdown
        with open(out / "full_document.md", "w") as f:
            f.write(self.get_markdown())
        
        # Save chunks for embedding
        chunks = [c.to_dict() for c in self.get_all_chunks()]
        with open(out / "chunks.json", "w") as f:
            json.dump(chunks, f, indent=2)
        
        return str(out)
    
    def summary(self):
        chunks = self.get_all_chunks()
        types = {}
        for c in chunks:
            types[c.chunk_type] = types.get(c.chunk_type, 0) + 1
        return {
            "source": self.source_path,
            "pages": self.total_pages,
            "chunks": len(chunks),
            "by_type": types,
            "time_ms": self.extraction_time_ms
        }


class Extractor:
    """Extract content from documents using PaddleOCR + Layout Detection + VLM."""
    
    def __init__(self, use_vlm=True, verbose=True):
        self.use_vlm = use_vlm
        self.verbose = verbose
        
        # Lazy loaded
        self._ocr = None
        self._layout = None
        self._reader = None
        self._vlm = None
    
    def log(self, msg):
        if self.verbose:
            click.echo(msg)
    
    # Lazy loading
    @property
    def ocr(self):
        if not self._ocr:
            self.log("🔧 Loading PaddleOCR...")
            self._ocr = PaddleOCR(lang=OCR_LANG)
        return self._ocr
    
    @property
    def layout(self):
        if not self._layout:
            self.log("🔧 Loading Layout Detection...")
            self._layout = LayoutDetection()
        return self._layout
    
    @property
    def reader(self):
        if not self._reader:
            self.log("🔧 Loading LayoutReader...")
            self._reader = LayoutLMv3ForTokenClassification.from_pretrained("hantian/layoutreader")
        return self._reader
    
    @property
    def vlm(self):
        if not self._vlm and self.use_vlm:
            self.log("🔧 Loading Claude VLM...")
            self._vlm = ChatAnthropic(model=VLM_MODEL, temperature=0)
        return self._vlm
    
    def extract(self, doc_path, output_dir=None):
        """Main extraction method."""
        start = time.time()
        doc_path = str(Path(doc_path).resolve())
        
        self.log(f"\n{'='*60}")
        self.log("  RAG DOCUMENT EXTRACTOR")
        self.log(f"{'='*60}")
        self.log(f"📁 File: {doc_path}")
        
        ext = Path(doc_path).suffix.lower()
        
        # Setup temp directory
        if output_dir:
            temp_dir = Path(output_dir) / "temp"
        else:
            temp_dir = Path(doc_path).parent / ".temp"
        temp_dir.mkdir(parents=True, exist_ok=True)
        
        # Get images
        if ext == ".pdf":
            images = self._pdf_to_images(doc_path, str(temp_dir))
        elif ext in [".png", ".jpg", ".jpeg", ".tiff", ".bmp"]:
            images = [doc_path]
        else:
            raise ValueError(f"Unsupported format: {ext}")
        
        self.log(f"📄 Pages: {len(images)}")
        
        # Process each page
        pages = []
        for i, img_path in enumerate(images):
            page = self._process_page(img_path, i + 1)
            pages.append(page)
        
        time_ms = int((time.time() - start) * 1000)
        
        result = Document(
            pages=pages,
            source_path=doc_path,
            total_pages=len(pages),
            extraction_time_ms=time_ms
        )
        
        # Print summary
        self.log(f"\n{'='*60}")
        self.log("  ✅ EXTRACTION COMPLETE")
        self.log(f"{'='*60}")
        s = result.summary()
        self.log(f"Pages: {s['pages']} | Chunks: {s['chunks']} | Time: {s['time_ms']}ms")
        
        return result
    
    def _pdf_to_images(self, pdf_path, output_dir):
        """Convert PDF pages to images."""
        import fitz
        self.log("📑 Converting PDF to images...")
        
        doc = fitz.open(pdf_path)
        paths = []
        for i, page in enumerate(doc):
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
            path = os.path.join(output_dir, f"page_{i+1}.png")
            pix.save(path)
            paths.append(path)
        doc.close()
        return paths
    
    def _process_page(self, img_path, page_num):
        """Process a single page."""
        self.log(f"\n📄 Page {page_num}")
        
        img = Image.open(img_path)
        w, h = img.size
        
        # Run OCR
        self.log("  ├─ OCR...")
        ocr_result = self.ocr.predict(img_path)[0]
        ocr_regions = []
        for text, score, poly in zip(ocr_result['rec_texts'], ocr_result['rec_scores'], ocr_result['rec_polys']):
            xs = [p[0] for p in poly]
            ys = [p[1] for p in poly]
            ocr_regions.append({
                "text": text, "confidence": score,
                "bbox": (min(xs), min(ys), max(xs), max(ys))
            })
        
        # Get reading order
        self.log("  ├─ Reading order...")
        reading_order = self._get_reading_order(ocr_regions, w, h)
        
        # Run layout detection
        self.log("  ├─ Layout detection...")
        layout_result = self.layout.predict(img_path)[0]
        layout_regions = []
        for box in layout_result['boxes']:
            if box['score'] >= MIN_CONFIDENCE:
                layout_regions.append({
                    "type": box['label'].lower(),
                    "bbox": tuple(int(x) for x in box['coordinate']),
                    "confidence": box['score']
                })
        layout_regions.sort(key=lambda r: (r['bbox'][1], r['bbox'][0]))
        
        # Extract content from each region
        self.log("  ├─ Extracting content...")
        chunks = []
        for i, region in enumerate(layout_regions):
            rtype = LAYOUT_MAP.get(region['type'], 'text')
            content = self._extract_content(region, img, ocr_regions, reading_order, rtype)
            
            if not content.strip():
                continue
            
            bbox = BoundingBox.from_pixels(*region['bbox'], w, h)
            chunk = Chunk(
                chunk_id=f"p{page_num}_c{i}_{rtype}",
                content=content.strip(),
                chunk_type=rtype,
                bbox=bbox,
                page=page_num,
                reading_order=i,
                confidence=region['confidence']
            )
            chunks.append(chunk)
        
        # Fallback if no layout regions
        if not chunks and ocr_regions:
            self.log("  ├─ Using full OCR text")
            ordered = sorted(enumerate(ocr_regions), key=lambda x: reading_order[x[0]] if x[0] < len(reading_order) else x[0])
            text = " ".join(r['text'] for _, r in ordered)
            chunks.append(Chunk(
                chunk_id=f"p{page_num}_c0_text",
                content=text,
                chunk_type="text",
                bbox=BoundingBox(0, 0, 1, 1),
                page=page_num
            ))
        
        # Generate markdown
        self.log("  └─ Done")
        markdown = self._to_markdown(chunks)
        
        return Page(page_num, markdown, chunks, w, h)
    
    def _get_reading_order(self, ocr_regions, w, h):
        """Determine reading order using LayoutLMv3."""
        if not ocr_regions:
            return []
        
        boxes = []
        for r in ocr_regions:
            x1, y1, x2, y2 = r['bbox']
            boxes.append([int(x1/w*1000), int(y1/h*1000), int(x2/w*1000), int(y2/h*1000)])
        
        inputs = {
            "bbox": torch.tensor([boxes]),
            "input_ids": torch.tensor([[0] * len(boxes)]),
            "attention_mask": torch.tensor([[1] * len(boxes)])
        }
        
        logits = self.reader(**inputs).logits.cpu().squeeze(0)
        return logits.argmax(dim=-1).tolist()[:len(boxes)]
    
    def _extract_content(self, region, img, ocr_regions, reading_order, rtype):
        """Extract content from a region."""
        vlm_types = {'table', 'chart', 'figure', 'form'}
        
        if rtype in vlm_types and self.use_vlm:
            # Use VLM for visual content
            x1, y1, x2, y2 = region['bbox']
            cropped = img.crop((max(0, x1-10), max(0, y1-10), min(img.width, x2+10), min(img.height, y2+10)))
            
            # Convert to base64
            buf = BytesIO()
            cropped.save(buf, format='PNG')
            b64 = base64.b64encode(buf.getvalue()).decode()
            
            prompt = PROMPTS.get(rtype, PROMPTS['mixed'])
            msg = HumanMessage(content=[
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}
            ])
            return self.vlm.invoke([msg]).content
        else:
            # Use OCR text
            x1, y1, x2, y2 = region['bbox']
            matching = []
            for i, r in enumerate(ocr_regions):
                rx1, ry1, rx2, ry2 = r['bbox']
                if rx1 < x2 and rx2 > x1 and ry1 < y2 and ry2 > y1:
                    order = reading_order[i] if i < len(reading_order) else i
                    matching.append((order, r['text']))
            matching.sort()
            return " ".join(t for _, t in matching)
    
    def _to_markdown(self, chunks):
        """Convert chunks to markdown."""
        parts = []
        for c in sorted(chunks, key=lambda x: x.reading_order):
            if c.chunk_type == 'title':
                parts.append(f"# {c.content}\n")
            elif c.chunk_type == 'table':
                parts.append(f"\n{c.content}\n")
            else:
                parts.append(f"{c.content}\n")
        return "\n".join(parts)


# CLI
@click.group(invoke_without_command=True)
@click.pass_context
def cli(ctx):
    """RAG Document Extractor - Extract content from PDFs and images."""
    if ctx.invoked_subcommand is None:
        click.echo(ctx.get_help())


@cli.command()
@click.argument("document", type=click.Path(exists=True))
@click.option("-o", "--output", default="./extraction_output", help="Output directory")
@click.option("--no-vlm", is_flag=True, help="Disable VLM (faster)")
@click.option("-q", "--quiet", is_flag=True, help="Quiet mode")
def extract(document, output, no_vlm, quiet):
    """Extract content from a document."""
    extractor = Extractor(use_vlm=not no_vlm, verbose=not quiet)
    result = extractor.extract(document, output)
    result.save(output)
    
    s = result.summary()
    click.echo(f"\n✅ Saved to {output}")
    click.echo(f"   {s['chunks']} chunks extracted in {s['time_ms']}ms")


@cli.command()
@click.argument("name", default="report")
@click.option("--no-vlm", is_flag=True)
def test(name, no_vlm):
    """Test with a sample document."""
    if name not in TEST_DOCS:
        click.echo(f"Unknown: {name}. Available: {list(TEST_DOCS.keys())}")
        return
    
    doc = TEST_DOCS[name]
    if not Path(doc['path']).exists():
        click.echo(f"File not found: {doc['path']}")
        return
    
    click.echo(f"🧪 Testing: {name} - {doc['desc']}")
    extractor = Extractor(use_vlm=not no_vlm)
    result = extractor.extract(doc['path'], f"./test_output/{name}")
    result.save(f"./test_output/{name}")
    click.echo("✅ Done")


@cli.command("list")
def list_docs():
    """List available test documents."""
    click.echo("\nTest Documents:")
    for name, doc in TEST_DOCS.items():
        exists = "✓" if Path(doc['path']).exists() else "✗"
        click.echo(f"  {exists} {name}: {doc['path']}")


if __name__ == "__main__":
    cli()
