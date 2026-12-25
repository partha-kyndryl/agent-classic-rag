from corpora.edgar_distractors import html_pages, is_finbench, period_label, round_robin


def test_pages_split_at_the_filings_own_page_breaks_and_drop_hidden_xbrl():
    doc = ('<html><body><div style="display:none"><ix:header>dei:EntityName HIDDEN</ix:header></div>'
           '<p>Item 7. Revenue</p><table><tr><td>Revenue</td><td>1,200</td></tr></table>'
           '<hr style="page-break-after: always"/><p>Item 8. Cash flows</p></body></html>')
    pages = html_pages(doc)
    assert len(pages) == 2
    assert "HIDDEN" not in "".join(pages)
    assert "Revenue   1,200" in pages[0]
    assert pages[1] == "Item 8. Cash flows"


def test_a_filing_without_page_breaks_is_cut_at_blank_lines():
    doc = "".join(f"<p>{'x' * 1000}</p><p></p>" for _ in range(10))
    pages = html_pages(doc, fallback_chars=2500)
    assert len(pages) > 1
    assert all(len(p) <= 2500 + 2 for p in pages)


def test_a_10k_for_a_year_ending_in_january_carries_the_prior_years_label():
    assert period_label({"form": "10-K", "reportDate": "2023-01-28"}) == "2022"
    assert period_label({"form": "10-K", "reportDate": "2022-12-31"}) == "2022"
    assert period_label({"form": "10-Q", "reportDate": "2021-03-31"}) == "2021Q1"


def test_financebench_filings_are_recognised_by_accession_or_by_period():
    f = {"form": "10-K", "accessionNumber": "0001558370-16-003162", "reportDate": "2015-12-31"}
    assert is_finbench("3M", f, {"0001558370-16-003162"}, set())
    other = {**f, "accessionNumber": "x"}
    assert is_finbench("3M", other, set(), {("3M", "10-K", "2015")})
    assert not is_finbench("3M", other, set(), {("3M", "10-K", "2019")})
    assert not is_finbench("Boeing", other, set(), {("3M", "10-K", "2015")})


def test_peers_are_taken_one_sic_code_at_a_time():
    peers = [{"sic": "A", "n": 1}, {"sic": "A", "n": 2}, {"sic": "B", "n": 3}]
    assert [p["n"] for p in round_robin(peers)] == [1, 3, 2]


def test_paragraphs_inside_a_table_cell_stay_on_the_row():
    doc = "<table><tr><td><p>Net</p><p>sales</p></td><td><p>1,200</p></td></tr><tr><td>Cost</td><td>800</td></tr></table>"
    assert html_pages(doc) == ["Net sales   1,200\nCost   800"]


def test_source_line_breaks_and_split_money_cells_read_like_a_layout_table():
    doc = "<table><tr>\n<td>Balance</td>\n<td>$</td><td>(188</td><td>)</td>\n<td>$</td><td>3,715</td></tr></table>"
    assert html_pages(doc) == ["Balance   $ (188)   $ 3,715"]
