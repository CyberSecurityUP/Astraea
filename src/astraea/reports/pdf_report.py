from __future__ import annotations

import uuid
from pathlib import Path

from jinja2 import Environment, FileSystemLoader
from sqlalchemy.ext.asyncio import AsyncSession

from astraea.reports.json_report import generate_json_report

_TEMPLATES_DIR = Path(__file__).parent / "templates"


def _get_jinja_env() -> Environment:
    return Environment(
        loader=FileSystemLoader(str(_TEMPLATES_DIR)),
        autoescape=True,
    )


async def generate_pdf_report(
    submission_id: uuid.UUID,
    db: AsyncSession,
    locale: str = "en",
) -> bytes:
    """Generate a PDF forensic report using WeasyPrint + Jinja2."""
    report_data = await generate_json_report(submission_id, db, locale)

    env = _get_jinja_env()
    template_name = f"report_{locale}.html"
    try:
        template = env.get_template(template_name)
    except Exception:
        template = env.get_template("report_en.html")

    html_content = template.render(report=report_data)

    from weasyprint import HTML

    pdf_bytes = HTML(string=html_content).write_pdf()
    return pdf_bytes
