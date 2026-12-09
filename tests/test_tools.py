import sqlite3

import pytest

from querycraft.agent.tools import (
    PREVIEW_ROWS,
    TOOLS,
    Action,
    parse_action,
    render_tools,
    run_tool,
)


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "schools.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE schools (id INTEGER PRIMARY KEY, County TEXT, Magnet INTEGER);
        INSERT INTO schools VALUES (1, 'Alameda', 1), (2, 'Alpine', 0), (3, 'Alameda', 0);
        CREATE TABLE big (n INTEGER);
        """
    )
    conn.executemany("INSERT INTO big VALUES (?)", [(i,) for i in range(25)])
    conn.commit()
    conn.close()
    return path


# --- parse_action ---------------------------------------------------------------------

def test_parse_plain_json():
    a = parse_action('{"name": "run_sql", "arguments": {"sql": "SELECT 1"}}')
    assert a == Action("run_sql", {"sql": "SELECT 1"})


def test_parse_json_after_reasoning_and_in_fence():
    text = ('I should check the county spelling first.\n```json\n'
            '{"name": "find_values", "arguments": {"table": "schools", "column": "County", '
            '"search": "alam"}}\n```')
    a = parse_action(text)
    assert a.name == "find_values" and a.args["search"] == "alam"


def test_parse_takes_the_last_call():
    text = ('{"name": "run_sql", "arguments": {"sql": "SELECT 1"}}\nActually:\n'
            '{"name": "submit_answer", "arguments": {"sql": "SELECT 2"}}')
    assert parse_action(text) == Action("submit_answer", {"sql": "SELECT 2"})


def test_parse_tolerates_raw_newlines_inside_sql():
    text = '{"name": "run_sql", "arguments": {"sql": "SELECT *\nFROM schools"}}'
    assert parse_action(text).args["sql"] == "SELECT *\nFROM schools"


def test_parse_alternative_spellings_and_string_arguments():
    assert parse_action('{"tool": "describe_table", "args": {"table": "schools"}}') == \
        Action("describe_table", {"table": "schools"})
    a = parse_action('{"name": "run_sql", "arguments": "{\\"sql\\": \\"SELECT 1\\"}"}')
    assert a.args == {"sql": "SELECT 1"}


def test_parse_ignores_json_without_a_tool_name():
    assert parse_action('{"answer": 3}') is None
    assert parse_action("```sql\nSELECT 1\n```") is None
    assert parse_action("{broken json") is None


# --- tools ------------------------------------------------------------------------------

def test_run_sql_shows_count_and_rows(db):
    out = run_tool(db, Action("run_sql", {"sql": "SELECT County FROM schools ORDER BY id"}))
    assert out.startswith("3 rows:")
    assert "County\nAlameda\nAlpine\nAlameda" in out


def test_run_sql_preview_is_capped(db):
    out = run_tool(db, Action("run_sql", {"sql": "SELECT n FROM big"}))
    assert out.startswith(f"25 rows (showing the first {PREVIEW_ROWS})")
    assert len(out.splitlines()) == 1 + 1 + PREVIEW_ROWS  # summary + header + rows


def test_run_sql_empty_and_error(db):
    assert run_tool(db, Action("run_sql", {"sql": "SELECT * FROM schools WHERE id = 9"})) \
        == "The query returned 0 rows."
    assert "no such column" in run_tool(db, Action("run_sql", {"sql": "SELECT nope FROM schools"}))


def test_run_sql_is_read_only(db):
    out = run_tool(db, Action("run_sql", {"sql": "DROP TABLE schools"}))
    assert out.startswith("Error:")


def test_find_values_matches_case_insensitively(db):
    out = run_tool(db, Action("find_values", {"table": "SCHOOLS", "column": "county",
                                              "search": "ALA"}))
    assert "'Alameda'" in out and "Alpine" not in out


def test_find_values_no_match_shows_examples(db):
    out = run_tool(db, Action("find_values", {"table": "schools", "column": "County",
                                              "search": "Fresno"}))
    assert "No value" in out and "'Alameda'" in out and "'Alpine'" in out


def test_find_values_empty_search_and_bad_names(db):
    assert "Example values" in run_tool(db, Action("find_values", {"table": "schools",
                                                                   "column": "County"}))
    assert "Tables: big, schools" in run_tool(db, Action("find_values", {
        "table": "school", "column": "County", "search": "a"}))
    assert "Columns: id, County, Magnet" in run_tool(db, Action("find_values", {
        "table": "schools", "column": "country", "search": "a"}))


def test_describe_table(db):
    out = run_tool(db, Action("describe_table", {"table": "`schools`"}))
    assert out.startswith("CREATE TABLE schools") and "example rows" in out


def test_unknown_tool_missing_args_and_submit(db):
    assert "unknown tool 'drop_db'" in run_tool(db, Action("drop_db", {}))
    assert "needs the argument(s): sql" in run_tool(db, Action("run_sql", {}))
    # submit_answer ends the loop in the graph; it is not something to "run"
    assert run_tool(db, Action("submit_answer", {"sql": "SELECT 1"})).startswith("Error")


def test_render_tools_documents_every_tool():
    docs = render_tools()
    for name in TOOLS:
        assert f'"name": "{name}"' in docs
