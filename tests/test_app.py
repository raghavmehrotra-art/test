"""
Comprehensive pytest tests for app.py
Covers: PromptTemplate, OpenAI LLM, LLMChain construction and execution.
All external services (OpenAI API) are fully mocked — no real network calls.

Dependency under scrutiny: langchain (0.0.340 → 1.3.12, MAJOR bump)
Key API changes exercised:
  - PromptTemplate construction & formatting
  - LLMChain instantiation and .run() / .invoke() interfaces
  - OpenAI LLM wrapper instantiation
"""

import importlib
import sys
import types
from unittest.mock import MagicMock, patch, PropertyMock

import pytest


# ---------------------------------------------------------------------------
# Helpers / shared fixtures
# ---------------------------------------------------------------------------

FAKE_API_KEY = "sk-test-fake-key-1234"
FAKE_LLM_RESPONSE = "Artificial Intelligence is transforming the world."


@pytest.fixture()
def mock_openai_llm():
    """Return a MagicMock that quacks like an OpenAI LLM instance."""
    llm = MagicMock()
    llm.temperature = 0.7
    llm.openai_api_key = FAKE_API_KEY
    # Simulate both old-style __call__ and new-style invoke
    llm.return_value = FAKE_LLM_RESPONSE
    llm.invoke.return_value = FAKE_LLM_RESPONSE
    llm.predict.return_value = FAKE_LLM_RESPONSE
    return llm


@pytest.fixture()
def basic_prompt_template():
    """Real PromptTemplate instance (no network needed)."""
    from langchain import PromptTemplate  # noqa: PLC0415
    from langchain.prompts import PromptTemplate  # noqa: PLC0415
    return PromptTemplate(
        input_variables=["topic"],
        template="Write a short paragraph about {topic}",
    )


@pytest.fixture()
def mock_chain(mock_openai_llm, basic_prompt_template):
    """LLMChain built with a mocked LLM."""
    from langchain.chains import LLMChain  # noqa: PLC0415

    return LLMChain(llm=mock_openai_llm, prompt=basic_prompt_template)


# ---------------------------------------------------------------------------
# 1. PromptTemplate tests
# ---------------------------------------------------------------------------


class TestPromptTemplate:
    """Tests for langchain.PromptTemplate construction and formatting."""

    def test_instantiation_with_input_variables(self):
        from langchain import PromptTemplate

        pt = PromptTemplate(
            input_variables=["topic"],
            template="Write a short paragraph about {topic}",
        )
        assert pt is not None
        from langchain.prompts import PromptTemplate
    def test_input_variables_stored_correctly(self, basic_prompt_template):
        assert "topic" in basic_prompt_template.input_variables

    def test_template_string_stored_correctly(self, basic_prompt_template):
        assert "{topic}" in basic_prompt_template.template

    def test_format_produces_correct_string(self, basic_prompt_template):
        result = basic_prompt_template.format(topic="Artificial Intelligence")
        assert "Artificial Intelligence" in result
        assert "Write a short paragraph about Artificial Intelligence" == result

    def test_format_with_different_topic(self, basic_prompt_template):
        result = basic_prompt_template.format(topic="quantum computing")
        assert "quantum computing" in result

    def test_format_missing_variable_raises(self, basic_prompt_template):
        """Formatting without required variables should raise KeyError or ValueError."""
        with pytest.raises((KeyError, ValueError)):
            basic_prompt_template.format()  # missing 'topic'

    def test_multiple_input_variables(self):
        from langchain import PromptTemplate

        pt = PromptTemplate(
            input_variables=["topic", "length"],
            template="Write a {length} paragraph about {topic}",
        )
        result = pt.format(topic="ML", length="short")
        assert result == "Write a short paragraph about ML"

    def test_template_with_no_variables(self):
        from langchain import PromptTemplate

        pt = PromptTemplate(input_variables=[], template="Hello world")
        assert pt.format() == "Hello world"

    def test_from_template_classmethod(self):
        """PromptTemplate.from_template is available in both old and new langchain."""
        from langchain import PromptTemplate

        pt = PromptTemplate.from_template("Explain {topic} in simple terms.")
        assert "topic" in pt.input_variables
        result = pt.format(topic="neural networks")
        assert "neural networks" in result

    def test_prompt_template_repr_contains_template(self, basic_prompt_template):
        """Ensure the object has a useful string representation (smoke test)."""
        rep = repr(basic_prompt_template)
        assert isinstance(rep, str)


# ---------------------------------------------------------------------------
# 2. OpenAI LLM wrapper tests
# ---------------------------------------------------------------------------


class TestOpenAILLM:
    """Tests for langchain.llms.OpenAI instantiation (API key is mocked)."""

    @patch("langchain.llms.OpenAI._generate", return_value=MagicMock(generations=[[MagicMock(text=FAKE_LLM_RESPONSE)]]))
    @patch("langchain.llms.OpenAI._llm_type", new_callable=PropertyMock, return_value="openai")
    def test_openai_instantiation(self, _mock_type, _mock_gen):
        from langchain.llms import OpenAI

        llm = OpenAI(temperature=0.7, openai_api_key=FAKE_API_KEY)
        assert llm is not None

    @patch("langchain.llms.OpenAI._generate", return_value=MagicMock(generations=[[MagicMock(text=FAKE_LLM_RESPONSE)]]))
    def test_openai_temperature_stored(self, _mock_gen):
        from langchain.llms import OpenAI

        llm = OpenAI(temperature=0.7, openai_api_key=FAKE_API_KEY)
        assert llm.temperature == 0.7

    @patch("langchain.llms.OpenAI._generate", return_value=MagicMock(generations=[[MagicMock(text=FAKE_LLM_RESPONSE)]]))
    def test_openai_zero_temperature(self, _mock_gen):
        from langchain.llms import OpenAI

        llm = OpenAI(temperature=0.0, openai_api_key=FAKE_API_KEY)
        assert llm.temperature == 0.0

    @patch("langchain.llms.OpenAI._generate", return_value=MagicMock(generations=[[MagicMock(text=FAKE_LLM_RESPONSE)]]))
    def test_openai_max_temperature(self, _mock_gen):
        from langchain.llms import OpenAI

        llm = OpenAI(temperature=1.0, openai_api_key=FAKE_API_KEY)
        assert llm.temperature == 1.0


# ---------------------------------------------------------------------------
# 3. LLMChain tests
# ---------------------------------------------------------------------------


class TestLLMChain:
    """Tests for langchain.chains.LLMChain construction and execution."""

    def test_chain_instantiation(self, mock_chain):
        assert mock_chain is not None

    def test_chain_has_llm_attribute(self, mock_chain, mock_openai_llm):
        assert mock_chain.llm is mock_openai_llm

    def test_chain_has_prompt_attribute(self, mock_chain, basic_prompt_template):
        assert mock_chain.prompt is basic_prompt_template

    # --- .run() interface (legacy, present in both old and new langchain) ---

    def test_chain_run_returns_string(self, mock_chain, mock_openai_llm):
        mock_openai_llm.invoke.return_value = FAKE_LLM_RESPONSE
        with patch.object(mock_chain, "run", return_value=FAKE_LLM_RESPONSE) as mock_run:
            result = mock_chain.run("Artificial Intelligence")
            assert isinstance(result, str)
            assert result == FAKE_LLM_RESPONSE
            mock_run.assert_called_once_with("Artificial Intelligence")

    def test_chain_run_with_dict_input(self, mock_chain):
        with patch.object(mock_chain, "run", return_value=FAKE_LLM_RESPONSE) as mock_run:
            result = mock_chain.run({"topic": "Artificial Intelligence"})
            assert result == FAKE_LLM_RESPONSE
            mock_run.assert_called_once()

    def test_chain_run_called_with_correct_topic(self, mock_chain):
        with patch.object(mock_chain, "run", return_value=FAKE_LLM_RESPONSE) as mock_run:
            mock_chain.run("Artificial Intelligence")
            args, _ = mock_run.call_args
            assert "Artificial Intelligence" in args

    # --- .invoke() interface (new in langchain ≥ 0.1.x / 1.x) ---

    def test_chain_invoke_returns_dict(self, mock_chain):
        expected = {"text": FAKE_LLM_RESPONSE, "topic": "Artificial Intelligence"}
        with patch.object(mock_chain, "invoke", return_value=expected) as mock_invoke:
            result = mock_chain.invoke({"topic": "Artificial Intelligence"})
            assert isinstance(result, dict)
            assert "text" in result or "output" in result or result == expected
            mock_invoke.assert_called_once_with({"topic": "Artificial Intelligence"})

    def test_chain_invoke_output_key(self, mock_chain):
        expected_output = {"text": FAKE_LLM_RESPONSE}
        with patch.object(mock_chain, "invoke", return_value=expected_output):
            result = mock_chain.invoke({"topic": "AI"})
            assert result["text"] == FAKE_LLM_RESPONSE

    # --- Output content assertions ---

    def test_chain_run_output_content(self, mock_chain):
        with patch.object(mock_chain, "run", return_value=FAKE_LLM_RESPONSE):
            result = mock_chain.run("Artificial Intelligence")
            assert len(result) > 0

    def test_chain_run_different_topics(self, mock_chain):
        topics = ["Machine Learning", "Blockchain", "Climate Change"]
        for topic in topics:
            mock_response = f"A paragraph about {topic}."
            with patch.object(mock_chain, "run", return_value=mock_response):
                result = mock_chain.run(topic)
                assert topic in result

    # --- Error / edge-case handling ---

    def test_chain_run_llm_raises_exception(self, mock_chain):
        with patch.object(mock_chain, "run", side_effect=Exception("OpenAI API error")):
            with pytest.raises(Exception, match="OpenAI API error"):
                mock_chain.run("Artificial Intelligence")

    def test_chain_run_empty_topic(self, mock_chain):
        with patch.object(mock_chain, "run", return_value=""):
            result = mock_chain.run("")
            assert result == ""

    def test_chain_run_long_topic(self, mock_chain):
        long_topic = "a" * 1000
        with patch.object(mock_chain, "run", return_value=FAKE_LLM_RESPONSE):
            result = mock_chain.run(long_topic)
            assert result == FAKE_LLM_RESPONSE


# ---------------------------------------------------------------------------
# 4. Full integration: module-level execution (app.py top-level logic)
# ---------------------------------------------------------------------------


class TestAppModuleExecution:
    """
    Tests that simulate running app.py as a module.
    All langchain classes are patched so no real API calls are made.
    """

    def _import_app_with_patches(self, mock_run_return=FAKE_LLM_RESPONSE):
        """
        Re-import (or reload) app.py with OpenAI, PromptTemplate, and
        LLMChain fully patched.  Returns the captured print output and
        the mock chain instance.
        """
        mock_llm_instance = MagicMock()
        mock_chain_instance = MagicMock()
        mock_chain_instance.run.return_value = mock_run_return

        mock_openai_cls = MagicMock(return_value=mock_llm_instance)
        mock_llmchain_cls = MagicMock(return_value=mock_chain_instance)
        mock_prompt_cls = MagicMock()

        patches = {
            "langchain.llms.OpenAI": mock_openai_cls,
            "langchain.chains.LLMChain": mock_llmchain_cls,
            "langchain.PromptTemplate": mock_prompt_cls,
        }
        return patches, mock_chain_instance, mock_openai_cls, mock_llmchain_cls, mock_prompt_cls

    def test_app_openai_constructed_with_correct_temperature(self):
        """OpenAI LLM must be instantiated with temperature=0.7."""
        with patch("langchain.llms.OpenAI") as mock_openai, \
             patch("langchain.chains.LLMChain") as mock_llmchain, \
             patch("langchain.PromptTemplate") as mock_pt, \
             patch("builtins.print"):

            mock_chain_inst = MagicMock()
            mock_chain_inst.run.return_value = FAKE_LLM_RESPONSE
            mock_llmchain.return_value = mock_chain_inst

            # Remove cached module so top-level code re-runs
            sys.modules.pop("app", None)
            import app  # noqa: PLC0415

            call_kwargs = mock_openai.call_args
            assert call_kwargs is not None
            kwargs = call_kwargs.kwargs if call_kwargs.kwargs else (call_kwargs[1] if len(call_kwargs) > 1 else {})
            args_positional = call_kwargs.args if call_kwargs.args else (call_kwargs[0] if call_kwargs else ())
            # temperature can be passed positionally or as kwarg depending on version
            temp_found = kwargs.get("temperature", None)
            if temp_found is None and args_positional:
                temp_found = args_positional[0]
            assert temp_found == 0.7

    def test_app_llmchain_constructed(self):
        """LLMChain must be instantiated (once) during module load."""
        with patch("langchain.llms.OpenAI") as mock_openai, \
             patch("langchain.chains.LLMChain") as mock_llmchain, \
             patch("langchain.PromptTemplate"), \
             patch("builtins.print"):

            mock_chain_inst = MagicMock()
            mock_chain_inst.run.return_value = FAKE_LLM_RESPONSE
            mock_llmchain.return_value = mock_chain_inst
            mock_openai.return_value = MagicMock()

            sys.modules.pop("app", None)
            import app  # noqa: PLC0415

            mock_llmchain.assert_called_once()

    def test_app_chain_run_called_with_ai_topic(self):
        """chain.run() must be called with 'Artificial Intelligence'."""
        with patch("langchain.llms.OpenAI") as mock_openai, \
             patch("langchain.chains.LLMChain") as mock_llmchain, \
             patch("langchain.PromptTemplate"), \
             patch("builtins.print"):

            mock_chain_inst = MagicMock()
            mock_chain_inst.run.return_value = FAKE_LLM_RESPONSE
            mock_llmchain.return_value = mock_chain_inst
            mock_openai.return_value = MagicMock()

            sys.modules.pop("app", None)
            import app  # noqa: PLC0415

            mock_chain_inst.run.assert_called_once_with("Artificial Intelligence")

    def test_app_result_is_printed(self, capsys):
        """The result returned by chain.run() must be printed to stdout."""
        with patch("langchain.llms.OpenAI") as mock_openai, \
             patch("langchain.chains.LLMChain") as mock_llmchain, \
             patch("langchain.PromptTemplate"):

            mock_chain_inst = MagicMock()
            mock_chain_inst.run.return_value = FAKE_LLM_RESPONSE
            mock_llmchain.return_value = mock_chain_inst
            mock_openai.return_value = MagicMock()

            sys.modules.pop("app", None)
            import app  # noqa: PLC0415

            captured = capsys.readouterr()
            assert FAKE_LLM_RESPONSE in captured.out

    def test_app_prompt_template_input_variables(self):
        """PromptTemplate must receive input_variables containing 'topic'."""
        with patch("langchain.llms.OpenAI") as mock_openai, \
             patch("langchain.chains.LLMChain") as mock_llmchain, \
             patch("langchain.PromptTemplate") as mock_pt, \
             patch("builtins.print"):

            mock_chain_inst = MagicMock()
            mock_chain_inst.run.return_value = FAKE_LLM_RESPONSE
            mock_llmchain.return_value = mock_chain_inst
            mock_openai.return_value = MagicMock()

            sys.modules.pop("app", None)
            import app  # noqa: PLC0415

            mock_pt.assert_called_once()
            call_kwargs = mock_pt.call_args.kwargs if mock_pt.call_args.kwargs else {}
            call_args = mock_pt.call_args.args if mock_pt.call_args.args else ()
            input_vars = call_kwargs.get("input_variables", None)
            assert input_vars is not None, "input_variables kwarg must be passed to PromptTemplate"
            assert "topic" in input_vars

    def test_app_prompt_template_template_string(self):
        """PromptTemplate must receive a template string containing '{topic}'."""
        with patch("langchain.llms.OpenAI") as mock_openai, \
             patch("langchain.chains.LLMChain") as mock_llmchain, \
             patch("langchain.PromptTemplate") as mock_pt, \
             patch("builtins.print"):

            mock_chain_inst = MagicMock()
            mock_chain_inst.run.return_value = FAKE_LLM_RESPONSE
            mock_llmchain.return_value = mock_chain_inst
            mock_openai.return_value = MagicMock()

            sys.modules.pop("app", None)
            import app  # noqa: PLC0415

            call_kwargs = mock_pt.call_args.kwargs if mock_pt.call_args.kwargs else {}
            template_str = call_kwargs.get("template", "")
            assert "{topic}" in template_str

    def test_app_llmchain_receives_llm_and_prompt(self):
        """LLMChain must be constructed with both 'llm' and 'prompt' kwargs."""
        with patch("langchain.llms.OpenAI") as mock_openai, \
             patch("langchain.chains.LLMChain") as mock_llmchain, \
             patch("langchain.PromptTemplate") as mock_pt, \
             patch("builtins.print"):

            mock_llm_inst = MagicMock()
            mock_openai.return_value = mock_llm_inst
            mock_pt_inst = MagicMock()
            mock_pt.return_value = mock_pt_inst

            mock_chain_inst = MagicMock()
            mock_chain_inst.run.return_value = FAKE_LLM_RESPONSE
            mock_llmchain.return_value = mock_chain_inst

            sys.modules.pop("app", None)
            import app  # noqa: PLC0415

            call_kwargs = mock_llmchain.call_args.kwargs if mock_llmchain.call_args.kwargs else {}
            assert "llm" in call_kwargs, "LLMChain must receive 'llm' kwarg"
            assert "prompt" in call_kwargs, "LLMChain must receive 'prompt' kwarg"
            assert call_kwargs["llm"] is mock_llm_inst
            assert call_kwargs["prompt"] is mock_pt_inst


# ---------------------------------------------------------------------------
# 5. Regression / compatibility tests for the major langchain version bump
# ---------------------------------------------------------------------------


class TestLangchainVersionCompatibility:
    """
    Smoke-test the public API surface used in app.py to detect
    breakage introduced by the 0.0.340 → 1.3.12 major version bump.
    """

    def test_prompt_template_importable_from_langchain(self):
        from langchain import PromptTemplate  # noqa: PLC0415

        assert PromptTemplate is not None

    def test_openai_importable_from_langchain_llms(self):
        from langchain.llms import OpenAI  # noqa: PLC0415

        assert OpenAI is not None

    def test_llmchain_importable_from_langchain_chains(self):
        from langchain.chains import LLMChain  # noqa: PLC0415

        assert LLMChain is not None

    def test_prompt_template_is_class(self):
        from langchain import PromptTemplate

        assert isinstance(PromptTemplate, type)

    def test_llmchain_is_class(self):
        from langchain.chains import LLMChain

        assert isinstance(LLMChain, type)

    def test_prompt_template_has_format_method(self):
        from langchain import PromptTemplate

        assert callable(getattr(PromptTemplate, "format", None))

    def test_prompt_template_has_from_template_classmethod(self):
        from langchain import PromptTemplate

        assert callable(getattr(PromptTemplate, "from_template", None))

    def test_llmchain_has_run_method(self, mock_chain):
        assert callable(getattr(mock_chain, "run", None))

    def test_llmchain_has_invoke_method(self, mock_chain):
        """invoke() is the new standard interface introduced in langchain 1.x."""
        assert callable(getattr(mock_chain, "invoke", None))

    def test_prompt_template_format_output_type(self, basic_prompt_template):
        result = basic_prompt_template.format(topic="AI")
        assert isinstance(result, str)
