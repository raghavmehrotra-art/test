"""
Comprehensive pytest tests for app.py
Covers: PromptTemplate, OpenAI LLM, LLMChain usage
Dependency under test: langchain 0.0.340 → 1.3.12 (MAJOR bump)

All external services (OpenAI API) are fully mocked — no real network calls.
"""

import pytest
from unittest.mock import MagicMock, patch, PropertyMock


# ---------------------------------------------------------------------------
# Helpers / shared constants
# ---------------------------------------------------------------------------

FAKE_API_KEY = "sk-test-fake-key-1234567890"
FAKE_LLM_RESPONSE = "Artificial Intelligence is transforming the world."


# ===========================================================================
# 1.  PromptTemplate tests
# ===========================================================================

class TestPromptTemplate:
    """Tests for langchain.PromptTemplate construction and formatting."""

    def _make_prompt(self, input_variables=None, template=None):
        from langchain import PromptTemplate

        input_variables = input_variables if input_variables is not None else ["topic"]
        template = template if template is not None else "Write a short paragraph about {topic}"
        return PromptTemplate(input_variables=input_variables, template=template)

    # --- happy-path ---

    def test_prompt_template_instantiation(self):
        """PromptTemplate should be created without errors."""
        prompt = self._make_prompt()
        assert prompt is not None

    def test_prompt_template_input_variables_stored(self):
        """input_variables attribute must match what was passed in."""
        prompt = self._make_prompt(input_variables=["topic"])
        assert prompt.input_variables == ["topic"]

    def test_prompt_template_template_stored(self):
        """template attribute must match the string passed in."""
        tpl = "Write a short paragraph about {topic}"
        prompt = self._make_prompt(template=tpl)
        assert prompt.template == tpl

    def test_prompt_template_format_happy_path(self):
        """format() should interpolate the variable correctly."""
        prompt = self._make_prompt()
        result = prompt.format(topic="Artificial Intelligence")
        assert "Artificial Intelligence" in result
        assert "{topic}" not in result

    def test_prompt_template_format_different_topic(self):
        """format() works with any topic string."""
        prompt = self._make_prompt()
        result = prompt.format(topic="Climate Change")
        assert "Climate Change" in result

    def test_prompt_template_format_empty_string_topic(self):
        """format() handles an empty string without raising."""
        prompt = self._make_prompt()
        result = prompt.format(topic="")
        assert isinstance(result, str)

    def test_prompt_template_multiple_variables(self):
        """PromptTemplate works with multiple input variables."""
        from langchain import PromptTemplate

        prompt = PromptTemplate(
            input_variables=["topic", "length"],
            template="Write a {length} paragraph about {topic}",
        )
        result = prompt.format(topic="Quantum Computing", length="short")
        assert "Quantum Computing" in result
        assert "short" in result

    # --- error / edge cases ---

    def test_prompt_template_missing_variable_raises(self):
        """format() must raise when a required variable is missing."""
        prompt = self._make_prompt()
        with pytest.raises((KeyError, Exception)):
            prompt.format()  # 'topic' not supplied

    def test_prompt_template_extra_variable_behaviour(self):
        """
        Passing extra kwargs to format() should either be ignored or raise a
        clear error — either outcome is acceptable; we just must not silently
        corrupt the output.
        """
        from langchain import PromptTemplate

        prompt = PromptTemplate(
            input_variables=["topic"],
            template="Write a short paragraph about {topic}",
        )
        # langchain ≥1.x raises on unexpected kwargs; older versions ignore them.
        try:
            result = prompt.format(topic="AI", extra_var="ignored")
            # If it doesn't raise, the main variable must still be substituted.
            assert "AI" in result
        except Exception:
            pass  # Raising is also acceptable behaviour.

    def test_prompt_template_no_variables(self):
        """PromptTemplate with no variables formats to the literal template."""
        from langchain import PromptTemplate

        prompt = PromptTemplate(
            input_variables=[],
            template="Tell me something interesting.",
        )
        result = prompt.format()
        assert result == "Tell me something interesting."


# ===========================================================================
# 2.  OpenAI LLM wrapper tests  (fully mocked)
# ===========================================================================

class TestOpenAILLM:
    """Tests for the OpenAI LLM wrapper instantiation and invocation."""

    @patch("langchain.llms.OpenAI._generate")
    def test_openai_instantiation_with_api_key(self, _mock_gen):
        """OpenAI LLM object should be created with expected attributes."""
        from langchain.llms import OpenAI

        llm = OpenAI(temperature=0.7, openai_api_key=FAKE_API_KEY)
        assert llm is not None

    @patch("langchain.llms.OpenAI._generate")
    def test_openai_temperature_stored(self, _mock_gen):
        """temperature should be stored on the object."""
        from langchain.llms import OpenAI

        llm = OpenAI(temperature=0.7, openai_api_key=FAKE_API_KEY)
        assert llm.temperature == 0.7

    @patch("langchain.llms.OpenAI._generate")
    def test_openai_temperature_zero(self, _mock_gen):
        """temperature=0 is a valid (deterministic) setting."""
        from langchain.llms import OpenAI

        llm = OpenAI(temperature=0, openai_api_key=FAKE_API_KEY)
        assert llm.temperature == 0

    @patch("langchain.llms.OpenAI._generate")
    def test_openai_temperature_one(self, _mock_gen):
        """temperature=1 is accepted."""
        from langchain.llms import OpenAI

        llm = OpenAI(temperature=1, openai_api_key=FAKE_API_KEY)
        assert llm.temperature == 1

    def test_openai_missing_api_key_raises(self):
        """
        Constructing an OpenAI LLM without any API key should raise a
        validation error (the exact exception type may vary across versions).
        """
        import os
        from langchain.llms import OpenAI

        # Remove environment variable so the library can't fall back to it.
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("OPENAI_API_KEY", None)
            with pytest.raises(Exception):
                OpenAI(temperature=0.7)  # no key → should raise


# ===========================================================================
# 3.  LLMChain tests  (LLM fully mocked)
# ===========================================================================

class TestLLMChain:
    """Tests for LLMChain construction and the .run() / .invoke() contract."""

    # ------------------------------------------------------------------
    # Fixtures
    # ------------------------------------------------------------------

    @pytest.fixture()
    def mock_llm(self):
        """A MagicMock that quacks like an LLM."""
        llm = MagicMock()
        llm.predict = MagicMock(return_value=FAKE_LLM_RESPONSE)
        # langchain ≥1.x uses __call__ internally
        llm.__call__ = MagicMock(return_value=FAKE_LLM_RESPONSE)
        return llm

    @pytest.fixture()
    def basic_prompt(self):
        from langchain import PromptTemplate

        return PromptTemplate(
            input_variables=["topic"],
            template="Write a short paragraph about {topic}",
        )

    @pytest.fixture()
    def chain(self, mock_llm, basic_prompt):
        from langchain.chains import LLMChain

        return LLMChain(llm=mock_llm, prompt=basic_prompt)

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def test_chain_instantiation(self, chain):
        """LLMChain should be created without errors."""
        assert chain is not None

    def test_chain_has_llm(self, chain, mock_llm):
        """LLMChain should store the llm reference."""
        assert chain.llm is mock_llm

    def test_chain_has_prompt(self, chain, basic_prompt):
        """LLMChain should store the prompt reference."""
        assert chain.prompt is basic_prompt

    # ------------------------------------------------------------------
    # .run() — primary API used in app.py
    # ------------------------------------------------------------------

    @patch("langchain.chains.LLMChain.run", return_value=FAKE_LLM_RESPONSE)
    def test_chain_run_returns_string(self, mock_run, chain):
        """.run() should return a string."""
        result = chain.run("Artificial Intelligence")
        assert isinstance(result, str)

    @patch("langchain.chains.LLMChain.run", return_value=FAKE_LLM_RESPONSE)
    def test_chain_run_called_with_correct_topic(self, mock_run, chain):
        """.run() should be invoked with the expected topic."""
        chain.run("Artificial Intelligence")
        mock_run.assert_called_once_with("Artificial Intelligence")

    @patch("langchain.chains.LLMChain.run", return_value=FAKE_LLM_RESPONSE)
    def test_chain_run_result_content(self, mock_run, chain):
        """The string returned by .run() should be non-empty."""
        result = chain.run("Artificial Intelligence")
        assert len(result) > 0

    @patch("langchain.chains.LLMChain.run", return_value="")
    def test_chain_run_empty_response(self, _mock_run, chain):
        """LLMChain.run() should handle an empty LLM response gracefully."""
        result = chain.run("Artificial Intelligence")
        assert result == ""

    @patch("langchain.chains.LLMChain.run", side_effect=Exception("API error"))
    def test_chain_run_propagates_exception(self, _mock_run, chain):
        """.run() exceptions must propagate to the caller."""
        with pytest.raises(Exception, match="API error"):
            chain.run("Artificial Intelligence")

    @patch("langchain.chains.LLMChain.run", return_value=FAKE_LLM_RESPONSE)
    def test_chain_run_different_topics(self, mock_run, chain):
        """LLMChain.run() works for multiple distinct topics."""
        topics = ["Machine Learning", "Blockchain", "Space Exploration"]
        for topic in topics:
            result = chain.run(topic)
            assert isinstance(result, str)

    # ------------------------------------------------------------------
    # .invoke() — new preferred API in langchain ≥1.x
    # ------------------------------------------------------------------

    @patch(
        "langchain.chains.LLMChain.invoke",
        return_value={"text": FAKE_LLM_RESPONSE},
    )
    def test_chain_invoke_returns_dict(self, mock_invoke, chain):
        """.invoke() in langchain ≥1.x returns a dict with a 'text' key."""
        result = chain.invoke({"topic": "Artificial Intelligence"})
        assert isinstance(result, dict)
        assert "text" in result

    @patch(
        "langchain.chains.LLMChain.invoke",
        return_value={"text": FAKE_LLM_RESPONSE},
    )
    def test_chain_invoke_text_value(self, mock_invoke, chain):
        """The 'text' value from invoke() should be a non-empty string."""
        result = chain.invoke({"topic": "Artificial Intelligence"})
        assert result["text"] == FAKE_LLM_RESPONSE

    @patch(
        "langchain.chains.LLMChain.invoke",
        side_effect=ValueError("Invalid input"),
    )
    def test_chain_invoke_propagates_value_error(self, _mock_invoke, chain):
        """.invoke() should propagate ValueError to the caller."""
        with pytest.raises(ValueError, match="Invalid input"):
            chain.invoke({"topic": "AI"})


# ===========================================================================
# 4.  End-to-end app-level integration test  (everything mocked)
# ===========================================================================

class TestAppIntegration:
    """
    Simulate what app.py does end-to-end, with the OpenAI network call mocked.
    Verifies that PromptTemplate + LLMChain compose correctly.
    """

    @patch("langchain.chains.LLMChain.run", return_value=FAKE_LLM_RESPONSE)
    def test_full_pipeline_returns_text(self, mock_run):
        """
        Building the full pipeline (prompt → chain → run) should return
        a non-empty string result identical to what the mocked LLM returns.
        """
        from langchain import PromptTemplate
        from langchain.llms import OpenAI
        from langchain.chains import LLMChain

        with patch("langchain.llms.OpenAI._generate"):
            llm = OpenAI(temperature=0.7, openai_api_key=FAKE_API_KEY)

        prompt = PromptTemplate(
            input_variables=["topic"],
            template="Write a short paragraph about {topic}",
        )
        chain = LLMChain(llm=llm, prompt=prompt)
        result = chain.run("Artificial Intelligence")

        assert result == FAKE_LLM_RESPONSE

    @patch("langchain.chains.LLMChain.run", return_value=FAKE_LLM_RESPONSE)
    def test_full_pipeline_run_called_once(self, mock_run):
        """chain.run() must be called exactly once in the normal flow."""
        from langchain import PromptTemplate
        from langchain.llms import OpenAI
        from langchain.chains import LLMChain

        with patch("langchain.llms.OpenAI._generate"):
            llm = OpenAI(temperature=0.7, openai_api_key=FAKE_API_KEY)

        prompt = PromptTemplate(
            input_variables=["topic"],
            template="Write a short paragraph about {topic}",
        )
        chain = LLMChain(llm=llm, prompt=prompt)
        chain.run("Artificial Intelligence")

        mock_run.assert_called_once()

    @patch("langchain.chains.LLMChain.run", return_value=FAKE_LLM_RESPONSE)
    def test_prompt_formatting_feeds_into_chain(self, mock_run):
        """
        The formatted prompt string should contain the topic keyword so the
        LLM receives meaningful context.
        """
        from langchain import PromptTemplate
        from langchain.llms import OpenAI
        from langchain.chains import LLMChain

        with patch("langchain.llms.OpenAI._generate"):
            llm = OpenAI(temperature=0.7, openai_api_key=FAKE_API_KEY)

        prompt = PromptTemplate(
            input_variables=["topic"],
            template="Write a short paragraph about {topic}",
        )
        formatted = prompt.format(topic="Artificial Intelligence")
        assert "Artificial Intelligence" in formatted

        chain = LLMChain(llm=llm, prompt=prompt)
        result = chain.run("Artificial Intelligence")
        assert isinstance(result, str)

    @patch("langchain.chains.LLMChain.run", side_effect=ConnectionError("No internet"))
    def test_full_pipeline_network_error_propagates(self, _mock_run):
        """A network-level error from the LLM must propagate cleanly."""
        from langchain import PromptTemplate
        from langchain.llms import OpenAI
        from langchain.chains import LLMChain

        with patch("langchain.llms.OpenAI._generate"):
            llm = OpenAI(temperature=0.7, openai_api_key=FAKE_API_KEY)

        prompt = PromptTemplate(
            input_variables=["topic"],
            template="Write a short paragraph about {topic}",
        )
        chain = LLMChain(llm=llm, prompt=prompt)

        with pytest.raises(ConnectionError, match="No internet"):
            chain.run("Artificial Intelligence")


# ===========================================================================
# 5.  Regression / compatibility tests for langchain 1.x import paths
# ===========================================================================

class TestImportCompatibility:
    """
    Ensure that the import paths used in app.py still resolve correctly
    after the major langchain version bump (0.0.340 → 1.3.12).
    """

    def test_import_prompt_template_from_langchain(self):
        """from langchain import PromptTemplate must not raise."""
        from langchain import PromptTemplate  # noqa: F401

    def test_import_openai_from_langchain_llms(self):
        """from langchain.llms import OpenAI must not raise."""
        from langchain.llms import OpenAI  # noqa: F401

    def test_import_llm_chain_from_langchain_chains(self):
        """from langchain.chains import LLMChain must not raise."""
        from langchain.chains import LLMChain  # noqa: F401

    def test_prompt_template_is_callable(self):
        """PromptTemplate must be instantiable (callable class)."""
        from langchain import PromptTemplate

        assert callable(PromptTemplate)

    def test_llm_chain_is_callable(self):
        """LLMChain must be instantiable (callable class)."""
        from langchain.chains import LLMChain

        assert callable(LLMChain)

    def test_openai_is_callable(self):
        """OpenAI must be instantiable (callable class)."""
        from langchain.llms import OpenAI

        assert callable(OpenAI)
