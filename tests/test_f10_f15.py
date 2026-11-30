import json
from pathlib import Path

import pytest

from app import research
from app.config import Settings
from app.skills import allowed_tools, load_skills, select_skill


def test_skill_discovery_selection_and_permissions(tmp_path: Path):
    folder = tmp_path / "custom"
    folder.mkdir()
    (folder / "SKILL.md").write_text(
        "---\nname: custom\ndescription: Custom flow\n"
        "triggers: special task\ntools: approved\n---\nDo the work.",
        encoding="utf-8",
    )
    skill = select_skill("Please do a special task", load_skills(tmp_path))
    assert skill is not None and skill.name == "custom"
    assert [tool.name for tool in allowed_tools(
        skill, [type("T", (), {"name": "approved"})(),
                type("T", (), {"name": "unapproved"})()]
    )] == ["approved"]
    assert select_skill("/skill custom", load_skills(tmp_path)) == skill


def test_research_queries_preserve_subject_and_add_angles():
    queries = research.plan_queries(
        "Tìm 5 paper về Image Dehazing năm 2025–2026, ưu tiên code, PSNR và SSIM"
    )
    assert len(queries) == 3
    assert all("Image Dehazing" in query for query in queries)
    assert "arxiv" in queries[1]
    assert research.publication_date("Fri, 27 Jun 2025 00:00:00 GMT").year == 2025
    assert research.source_type({"url": "https://github.com/topics/image-dehazing"}) == "other"
    assert research.source_type({"url": "https://arxiv.org/abs/2501.12345"}) == "paper"
    title = research._specific_title(
        {"title": "CVPR 2026 Open Access Repository",
         "url": "https://openaccess.thecvf.com/content/CVPR2026W/NTIRE/html/"
                "Ancuti_NT-HAZE_A_Benchmark_Dataset_CVPRW_2026_paper.html"},
        {"source": {"title": "CVPR 2026 Open Access Repository"}},
    )
    assert "NT-HAZE A Benchmark Dataset" in title
    fields = research.requested_fields("So sánh kiến trúc, datasets, PSNR, SSIM và code")
    assert fields == ("architecture", "datasets", "PSNR", "SSIM", "code")
    extracted = research.extract_fields("On RESIDE, PSNR 27.5 dB and SSIM 0.91.", fields)
    assert "27.5" in extracted["PSNR"]
    assert "0.91" in extracted["SSIM"]


@pytest.mark.asyncio
async def test_research_deduplicates_verifies_and_reads(monkeypatch, tmp_path):
    class FakeTool:
        def __init__(self, payload):
            self.payload = payload

        async def ainvoke(self, arguments):
            return json.dumps(self.payload(arguments))

    from app import fetch, search

    monkeypatch.setattr(search, "web_search", FakeTool(lambda _: {
        "ok": True, "sources": [
            {"title": "Paper", "url": "https://arxiv.org/abs/1",
             "snippet": "PSNR 25", "published_date": "Fri, 27 Jun 2025 00:00:00 GMT",
             "score": 0.8},
            {"title": "Old paper", "url": "https://arxiv.org/abs/old",
             "snippet": "old", "published_date": "2017-01-01", "score": 0.9},
        ]
    }))
    monkeypatch.setattr(fetch, "web_fetch", FakeTool(lambda _: {
        "ok": True, "content": "Paper content with datasets and metrics"
    }))
    report = await research.conduct_research(
        "Tìm paper Image Dehazing 2025 PSNR",
        Settings(_env_file=None, database_path=str(tmp_path / "x")),
    )
    assert len(report.sources) == 1
    assert report.sources[0]["published_date"] == "2025-06-27"
    assert "Paper content" in report.evidence_prompt()
    assert '"id": 1' in report.evidence_prompt()
    assert '"requested_fields": ["PSNR"]' in report.evidence_prompt()
