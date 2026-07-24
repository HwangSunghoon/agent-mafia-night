from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parent.parent


class FrontendContractTests(unittest.TestCase):
    def test_required_dom_contract_is_preserved(self) -> None:
        html = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
        required_ids = {
            "entry", "lobby", "game", "messages", "actionArea", "participants",
            "roleModal", "rulesModal", "resultModal", "sceneOverlay", "timerLabel",
            "voteSummary", "privateInfo", "voteWarning", "investigationModal", "rulesButton",
        }
        for element_id in required_ids:
            self.assertIn(f'id="{element_id}"', html)

    def test_existing_api_and_websocket_contract_is_preserved(self) -> None:
        script = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
        self.assertIn('api("/api/play"', script)
        self.assertIn('/api/play/${session.gameId}/actions', script)
        self.assertIn('/ws/play/${session.gameId}', script)
        self.assertIn("target: selectedReply?.playerId", script)
        for action in {"speech", "vote", "night_kill", "investigate", "protect"}:
            self.assertIn(action, script)
        self.assertIn("function showEliminationScene", script)
        self.assertIn("latestElimination.target === state.me.id", script)
        self.assertIn("투표까지 ${seconds}초", script)
        for event_kind in {"nomination_result", "nomination_runoff", "execution_vote_result"}:
            self.assertIn(f'"{event_kind}"', script)

    def test_pixel_stage_components_are_present(self) -> None:
        html = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
        script = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
        stylesheet = (ROOT / "static" / "style.css").read_text(encoding="utf-8")
        for element_id in {"pixelStage", "eventLogPanel", "logToggle", "closeLog"}:
            self.assertIn(f'id="{element_id}"', html)
        for renderer in {"createPixelPerson", "selectStageTarget", "compactStageText"}:
            self.assertIn(f"function {renderer}", script)
        for css_class in {".pixel-stage", ".pixel-person", ".character-bubble", ".event-log-panel"}:
            self.assertIn(css_class, stylesheet)
        self.assertIn("council-room-v2.png", stylesheet)
        self.assertIn("villager-8-v1.png", script)
        self.assertIn("minmax(390px,2fr)", stylesheet)
        self.assertNotIn('id="stagePhaseIcon"', html)
        self.assertIn('state.me.role !== "police"', script)

    def test_vote_countdown_has_seconds_without_urgent_animation(self) -> None:
        script = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
        stylesheet = (ROOT / "static" / "style.css").read_text(encoding="utf-8")
        self.assertIn("투표까지 ${seconds}초", script)
        self.assertNotIn("vote-count-pulse", stylesheet)


if __name__ == "__main__":
    unittest.main()
