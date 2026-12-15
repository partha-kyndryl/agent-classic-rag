from types import SimpleNamespace


def test_live_tool_specs_all_have_non_empty_descriptions(coordinator):
    specs = coordinator.tool_specs()
    assert specs
    for spec in specs:
        assert spec["toolSpec"]["description"]


def test_tool_specs_falls_back_to_name_when_description_is_empty(coordinator):
    class StubClient:
        async def list_tools(self):
            return SimpleNamespace(
                tools=[SimpleNamespace(name="blank", description="", input_schema={})]
            )

    coordinator._clients["stub"] = StubClient()
    specs = coordinator.tool_specs()

    stub_spec = next(s for s in specs if s["toolSpec"]["name"] == "stub__blank")
    assert stub_spec["toolSpec"]["description"] == "stub__blank"
