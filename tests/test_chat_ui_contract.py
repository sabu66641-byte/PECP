from pathlib import Path


HTML = (Path(__file__).resolve().parents[1] / "web" / "index.html").read_text(encoding="utf-8")


def test_sidebar_close_control_is_in_the_sidebar_header():
    sidebar_start = HTML.index('<aside class="sidebar"')
    sidebar_end = HTML.index("</aside>", sidebar_start)
    sidebar = HTML[sidebar_start:sidebar_end]
    assert 'class="sidebar-head-top"' in sidebar
    assert 'id="sidebarCloseButton"' in sidebar
    assert sidebar.index('class="brand-name">PECP') < sidebar.index('id="sidebarCloseButton"')
    assert 'id="sidebarToggle"' not in sidebar


def test_main_hamburger_is_reserved_for_reopening_the_sidebar():
    main_start = HTML.index('<main class="main">')
    main_end = HTML.index("</main>", main_start)
    main = HTML[main_start:main_end]
    assert 'id="sidebarToggle"' in main
    assert 'aria-label="会話履歴を開く"' in main


def test_per_message_internal_details_are_removed_from_the_interface():
    assert "内部処理の詳細" not in HTML
    assert 'class="details"' not in HTML
    assert 'class="details-content"' not in HTML


def test_settings_use_regular_sections_and_clear_local_history_action():
    assert 'class="settings-section"' in HTML
    assert 'id="clearHistoryButton"' in HTML
    assert 'id="settingsConnection"' in HTML
    assert 'id="settingsHistory"' in HTML
    assert "settings-actions button" in HTML


def test_settings_icon_is_a_simple_slider_control_not_an_irregular_gear_path():
    assert 'id="settingsButton"' in HTML
    assert '<path d="M4 6h16M4 12h16M4 18h16"/>' in HTML



def test_conversation_context_menu_supports_all_requested_actions():
    for label in ("ピン留め", "名前を変更", "アーカイブ", "チャットをロック", "削除"):
        assert label in HTML
    assert ".conversation-menu button.danger{color:#ff7777}" in HTML
    assert 'class="conversation-menu"' in HTML


def test_sidebar_overlay_dims_the_chat_instead_of_brightening_it():
    assert "background:rgba(0,0,0,.48)" in HTML
    assert "rgba(255,255,255,.075)" not in HTML


def test_archived_and_locked_conversations_have_persistent_metadata():
    assert "pinned:c.pinned===true" in HTML
    assert "archived:c.archived===true" in HTML
    assert "locked:c.locked===true" in HTML
    assert "history-archive-toggle" in HTML



def test_locked_chat_content_is_encrypted_at_rest():
    assert 'name:"AES-GCM"' in HTML
    assert 'name:"PBKDF2"' in HTML
    assert "iterations:210000" in HTML
    assert "lockCiphertext" in HTML
    assert "messages:c.locked?[]:" in HTML
