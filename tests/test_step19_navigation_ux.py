from pathlib import Path
from types import SimpleNamespace

from jinja2 import Environment, FileSystemLoader, select_autoescape


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_DIR = ROOT / "app" / "templates"
USER_PATHS = ["/", "/recommend", "/charts", "/battle", "/mentors", "/dance", "/my-music"]
PAGE_TEMPLATES = [
    "index.html",
    "recommendation.html",
    "charts.html",
    "battle.html",
    "mentors.html",
    "dance.html",
    "my_music.html",
    "evaluation.html",
    "player_pilot.html",
]


def render_header(path: str, query: dict[str, str] | None = None) -> str:
    environment = Environment(
        loader=FileSystemLoader(TEMPLATE_DIR),
        autoescape=select_autoescape(("html",)),
    )
    request = SimpleNamespace(url=SimpleNamespace(path=path), query_params=query or {})
    return environment.get_template("_site_header.html").render(request=request)


def test_all_user_and_experiment_pages_share_one_header() -> None:
    for name in PAGE_TEMPLATES:
        source = (TEMPLATE_DIR / name).read_text(encoding="utf-8")
        assert "{% include '_site_header.html' %}" in source, name
        assert '<header class="site-header"' not in source, name


def test_header_contains_complete_user_navigation_and_separate_lab() -> None:
    rendered = render_header("/")
    expected = {
        "/": "홈",
        "/?view=search#search": "음악 검색",
        "/recommend": "AI 맞춤 추천",
        "/charts": "숨은 명곡",
        "/battle": "블라인드 배틀",
        "/mentors": "AI 멘토",
        "/dance": "Dance Studio",
        "/my-music": "내 음악",
    }
    for href, label in expected.items():
        assert f'href="{href}"' in rendered
        assert f">{label}</a>" in rendered
    assert "개발자 실험실" in rendered
    assert 'href="/evaluate"' in rendered
    assert 'href="/player-pilot"' in rendered
    assert 'aria-label="주요 서비스"' in rendered
    assert 'aria-label="개발자 및 실험 기능"' in rendered


def test_current_page_is_exposed_with_aria_current() -> None:
    for path in USER_PATHS:
        rendered = render_header(path)
        assert rendered.count('aria-current="page"') == 1, path
    search_header = render_header("/", {"q": "piano"})
    assert 'href="/?view=search#search" aria-current="page"' in search_header
    evaluation_header = render_header("/evaluate")
    assert 'href="/evaluate" class="active" aria-current="page"' in evaluation_header
    assert "data-developer-menu open" in evaluation_header


def test_mobile_menu_has_accessible_controls_and_focus_management() -> None:
    header = (TEMPLATE_DIR / "_site_header.html").read_text(encoding="utf-8")
    script = (ROOT / "app" / "static" / "navigation.js").read_text(encoding="utf-8")
    assert 'aria-controls="site-navigation"' in header
    assert 'aria-expanded="false"' in header
    assert 'aria-label="전체 메뉴 열기"' in header
    assert 'aria-label="전체 메뉴 닫기"' in header
    assert 'event.key === "Escape"' in script
    assert 'event.key !== "Tab"' in script
    assert "element.getClientRects().length > 0" in script
    assert 'document.body.classList.toggle("nav-open"' in script
    assert "closeButton.focus()" in script
    assert "toggle.focus()" in script


def test_navigation_breakpoint_prevents_crowded_desktop_row() -> None:
    css = (ROOT / "app" / "static" / "styles.css").read_text(encoding="utf-8")
    assert "@media (max-width: 1180px)" in css
    assert ".site-navigation.open" in css
    assert "height: 100dvh" in css
    assert "body.nav-open { overflow: hidden; }" in css
    assert ".primary-nav { grid-template-columns: 1fr; }" in css
    body_rule = css.split("body {", 1)[1].split("}", 1)[0]
    assert "overflow-x" not in body_rule


def test_search_section_is_a_stable_navigation_target() -> None:
    source = (TEMPLATE_DIR / "index.html").read_text(encoding="utf-8")
    assert '<section id="search" class="search-shell' in source
