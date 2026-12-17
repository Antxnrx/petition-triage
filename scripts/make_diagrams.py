"""Regenerate the auto-generated diagrams from the code."""

import shutil
from pathlib import Path

from petition_triage.crewai_app.flow import PetitionFlow
from petition_triage.langgraph_app.graph import build_graph

OUT = Path(__file__).parents[1] / "docs" / "diagrams"
OUT.mkdir(parents=True, exist_ok=True)

mermaid = build_graph().get_graph(xray=True).draw_mermaid()
(OUT / "langgraph_auto.mmd").write_text(mermaid)

# CrewAI writes its plot and that page's assets to a temporary folder.
plot = Path(PetitionFlow().plot("crewai_flow.html", show=False))
for asset in plot.parent.glob("crewai_flow*"):
    shutil.copy(asset, OUT / asset.name)
print("\n".join(sorted(p.name for p in OUT.iterdir())))
