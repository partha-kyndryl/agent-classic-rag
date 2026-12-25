from evaluation.fault import drop_table_rows, is_table_row


def test_layout_table_rows_are_recognised():
    assert is_table_row("Net sales   $ 32,765   $ 31,657")
    assert is_table_row("   Operating income      (1,234)      5.6%")
    assert not is_table_row("Net sales rose 3% to $32.8 billion in 2018.")
    assert not is_table_row("Item 7.   Management's Discussion")


def test_the_fault_drops_table_rows_and_keeps_prose():
    text = "## Page 3\n\nRevenue grew.\nNet sales   32,765   31,657\nTotal   40   41\n"
    out, dropped = drop_table_rows(text)
    assert dropped == 2
    assert out == "## Page 3\n\nRevenue grew.\n"
