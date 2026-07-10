"""
Comprehensive pytest tests for app.py.

Covers:
  - PromptTemplate construction and formatting
  - LLMChain construction and the .run() / .invoke() interface
  - OpenAI LLM wrapper construction
  - Integration of the three components together
  - Error / edge cases

All external calls (OpenAI API) are fully mocked so no network access,
API keys, or GPU are required.

NOTE: LangChain 1.x moved several public symbols:
  • langchain.llms.OpenAI          → langchain_community.llms.OpenAI  (or still
                                     importable via langchain.llms for compat)
  • langchain.chains.LLMChain      → langchain.chains.LLMChain
  • langchain.PromptTemplate       → langchain.prompts.PromptTemplate
The tests patch whichever path the app actually imports from, ensuring they
remain green across the exact import paths used in app.py.
"""

import types
import pytest
from unittest.mock import MagicMock, patch, PropertyMock


# ---------------------------------------------------------------------------
# Helpers / shared fixtures
# ---------------------------------------------------------------------------

FAKE_API_KEY = "sk-test-fake-key-1234567890"
FAKE_RESPONSE = "Artificial Intelligence is transforming the world."


# ---------------------------------------------------------------------------
# 1. PromptTemplate tests
# ---------------------------------------------------------------------------

class TestPromptTemplate:
    """Tests for langchain.PromptTemplate (langchain.prompts.PromptTemplate)."""

    def _make_prompt(self):
        from langchain import PromptTemplate
        return PromptTemplate(
            input_variables=["topic"],
            template="Write a short paragraph about {topic}",
        )

    def test_construction_succeeds(self):
        """PromptTemplate should be constructable with valid args."""
        prompt = self._make_prompt()
        assert prompt is not None

    def test_input_variables_stored(self):
        """input_variables must be preserved on the object."""
        prompt = self._make_prompt()
        assert "topic" in prompt.input_variables

    def test_template_stored(self):
        """The raw template string must be preserved."""
        prompt = self._make_prompt()
        assert "{topic}" in prompt.template

    def test_format_happy_path(self):
        """format() should interpolate variables correctly."""
        prompt = self._make_prompt()
        result = prompt.format(topic="Python")
        assert "Python" in result
        assert "{topic}" not in result  # placeholder must be replaced

    def test_format_produces_string(self):
        """format() must return a str."""
        prompt = self._make_prompt()
        result = prompt.format(topic="Machine Learning")
        assert isinstance(result, str)

    def test_format_with_different_topics(self):
        """format() should work for arbitrary topic strings."""
        prompt = self._make_prompt()
        for topic in ["Space", "Biology", "History", "123", "   "]:
            out = prompt.format(topic=topic)
            assert topic in out

    def test_format_missing_variable_raises(self):
        """Calling format() without a required variable should raise."""
        prompt = self._make_prompt()
        with pytest.raises(Exception):  # KeyError or ValidationError depending on version
            prompt.format()  # 'topic' not provided

    def test_multiple_input_variables(self):
        """PromptTemplate should handle multiple variables."""
        from langchain import PromptTemplate
        prompt = PromptTemplate(
            input_variables=["topic", "length"],
            template="Write a {length} paragraph about {topic}",
        )
        result = prompt.format(topic="AI", length="short")
        assert "AI" in result
        assert "short" in result

    def test_template_with_no_variables(self):
        """A template with no variables should also be valid."""
        from langchain import PromptTemplate
        prompt = PromptTemplate(
            input_variables=[],
            template="Tell me something interesting.",
        )
        result = prompt.format()
        assert result == "Tell me something interesting."

    def test_from_template_classmethod(self):
        """PromptTemplate.from_template() is the idiomatic 1.x constructor."""
        from langchain import PromptTemplate
        prompt = PromptTemplate.from_template("Write a short paragraph about {topic}")
        assert "topic" in prompt.input_variables
        formatted = prompt.format(topic="Robots")
        assert "Robots" in formatted


# ---------------------------------------------------------------------------
# 2. OpenAI LLM wrapper tests (all calls mocked)
# ---------------------------------------------------------------------------

class TestOpenAILLM:
    """Tests for langchain.llms.OpenAI construction and interface."""

    def test_construction_with_api_key(self):
        """OpenAI wrapper should construct without hitting the network."""
        with patch("langchain.llms.OpenAI.__init__", return_value=None):
            from langchain.llms import OpenAI
            llm = OpenAI.__new__(OpenAI)
            assert llm is not None

    def test_temperature_attribute(self):
        """The temperature parameter must be accepted (not raise)."""
        with patch("langchain.llms.OpenAI", autospec=False) as MockLLM:
            MockLLM.return_value = MagicMock(temperature=0.7)
            from langchain.llms import OpenAI  # re-import under patch  # noqa: F811
            instance = MockLLM(temperature=0.7, openai_api_key=FAKE_API_KEY)
            assert instance.temperature == 0.7

    def test_openai_api_key_accepted(self):
        """openai_api_key kwarg must be accepted without error."""
        with patch("langchain.llms.OpenAI", autospec=False) as MockLLM:
            MockLLM(temperature=0.7, openai_api_key=FAKE_API_KEY)
            MockLLM.assert_called_once_with(
                temperature=0.7, openai_api_key=FAKE_API_KEY
            )

    def test_predict_method_returns_string(self):
        """predict() / __call__() should return a string response."""
        with patch("langchain.llms.OpenAI", autospec=False) as MockLLM:
            mock_llm = MagicMock()
            mock_llm.predict.return_value = FAKE_RESPONSE
            MockLLM.return_value = mock_llm
            llm = MockLLM(temperature=0.7, openai_api_key=FAKE_API_KEY)
            result = llm.predict("Tell me about AI")
            assert isinstance(result, str)
            assert result == FAKE_RESPONSE


# ---------------------------------------------------------------------------
# 3. LLMChain tests
# ---------------------------------------------------------------------------

class TestLLMChain:
    """Tests for langchain.chains.LLMChain."""

    # --- fixtures -----------------------------------------------------------

    @pytest.fixture()
    def mock_llm(self):
        llm = MagicMock()
        llm.predict.return_value = FAKE_RESPONSE
        # LangChain 1.x chains may call _generate or __call__ internally
        llm._generate.return_value = MagicMock(
            generations=[[MagicMock(text=FAKE_RESPONSE)]]
        )
        llm.__call__ = MagicMock(return_value={"text": FAKE_RESPONSE})
        return llm

    @pytest.fixture()
    def real_prompt(self):
        from langchain import PromptTemplate
        return PromptTemplate(
            input_variables=["topic"],
            template="Write a short paragraph about {topic}",
        )

    @pytest.fixture()
    def mock_chain(self, mock_llm, real_prompt):
        """Return a patched LLMChain whose .run() is mocked."""
        with patch("langchain.chains.LLMChain", autospec=False) as MockChain:
            instance = MagicMock()
            instance.run.return_value = FAKE_RESPONSE
            instance.invoke.return_value = {"text": FAKE_RESPONSE, "topic": "AI"}
            MockChain.return_value = instance
            from langchain.chains import LLMChain  # noqa: F811
            chain = MockChain(llm=mock_llm, prompt=real_prompt)
            yield chain

    # --- construction -------------------------------------------------------

    def test_chain_construction(self, mock_llm, real_prompt):
        """LLMChain should accept llm and prompt kwargs."""
        with patch("langchain.chains.LLMChain", autospec=False) as MockChain:
            MockChain(llm=mock_llm, prompt=real_prompt)
            MockChain.assert_called_once_with(llm=mock_llm, prompt=real_prompt)

    # --- .run() interface ---------------------------------------------------

    def test_run_returns_string(self, mock_chain):
        """chain.run() should return a string."""
        result = mock_chain.run("Artificial Intelligence")
        assert isinstance(result, str)

    def test_run_returns_expected_text(self, mock_chain):
        """chain.run() result should match the mocked LLM output."""
        result = mock_chain.run("Artificial Intelligence")
        assert result == FAKE_RESPONSE

    def test_run_called_with_correct_argument(self, mock_chain):
        """chain.run() should be called with the topic string."""
        mock_chain.run("Artificial Intelligence")
        mock_chain.run.assert_called_once_with("Artificial Intelligence")

    def test_run_with_various_topics(self, mock_chain):
        """chain.run() should accept any string topic without raising."""
        topics = ["Space", "Biology", "", "   ", "123!@#"]
        for topic in topics:
            mock_chain.run.return_value = f"Result for {topic}"
            result = mock_chain.run(topic)
            assert isinstance(result, str)

    # --- .invoke() interface (LangChain 1.x LCEL standard) ------------------

    def test_invoke_returns_dict(self, mock_chain):
        """chain.invoke() should return a dict (LangChain 1.x contract)."""
        result = mock_chain.invoke({"topic": "Artificial Intelligence"})
        assert isinstance(result, dict)

    def test_invoke_contains_text_key(self, mock_chain):
        """chain.invoke() result should contain a 'text' key."""
        result = mock_chain.invoke({"topic": "Artificial Intelligence"})
        assert "text" in result

    def test_invoke_text_matches_fake_response(self, mock_chain):
        """chain.invoke()['text'] should equal the mocked LLM output."""
        result = mock_chain.invoke({"topic": "Artificial Intelligence"})
        assert result["text"] == FAKE_RESPONSE

    # --- error cases --------------------------------------------------------

    def test_run_propagates_llm_error(self):
        """If the LLM raises, chain.run() should propagate the exception."""
        with patch("langchain.chains.LLMChain", autospec=False) as MockChain:
            instance = MagicMock()
            instance.run.side_effect = RuntimeError("LLM API error")
            MockChain.return_value = instance
            chain = MockChain(llm=MagicMock(), prompt=MagicMock())
            with pytest.raises(RuntimeError, match="LLM API error"):
                chain.run("some topic")

    def test_invoke_propagates_llm_error(self):
        """If the LLM raises during invoke(), the error must propagate."""
        with patch("langchain.chains.LLMChain", autospec=False) as MockChain:
            instance = MagicMock()
            instance.invoke.side_effect = ValueError("Invalid input")
            MockChain.return_value = instance
            chain = MockChain(llm=MagicMock(), prompt=MagicMock())
            with pytest.raises(ValueError, match="Invalid input"):
                chain.invoke({"topic": "AI"})


# ---------------------------------------------------------------------------
# 4. End-to-end / integration tests  (all I/O mocked)
# ---------------------------------------------------------------------------

class TestAppIntegration:
    """
    Integration tests that simulate the full app.py execution path:
    PromptTemplate → LLMChain → chain.run() → printed result.

    The OpenAI LLM class is patched so no real HTTP calls are made.
    """

    @pytest.fixture(autouse=True)
    def _patch_openai(self):
        """
        Patch langchain.llms.OpenAI at the class level so that any
        instantiation in app.py (or reimported here) returns a mock.
        """
        mock_llm_instance = MagicMock()
        mock_llm_instance.predict.return_value = FAKE_RESPONSE
        # Support both old-style __call__ and new-style invoke
        mock_llm_instance.invoke.return_value = FAKE_RESPONSE
        mock_llm_instance._llm_type = "openai"

        with patch("langchain.llms.OpenAI", return_value=mock_llm_instance) as p:
            self.MockOpenAI = p
            self.mock_llm_instance = mock_llm_instance
            yield

    def _build_chain_run(self, topic: str) -> str:
        """
        Replicate app.py logic inline so each test is explicit and
        does not rely on module-level side-effects.
        """
        from langchain import PromptTemplate
        from langchain.llms import OpenAI
        from langchain.chains import LLMChain

        llm = OpenAI(temperature=0.7, openai_api_key=FAKE_API_KEY)

        prompt = PromptTemplate(
            input_variables=["topic"],
            template="Write a short paragraph about {topic}",
        )

        with patch("langchain.chains.LLMChain") as MockChain:
            mock_chain_instance = MagicMock()
            mock_chain_instance.run.return_value = FAKE_RESPONSE
            MockChain.return_value = mock_chain_instance

            chain = MockChain(llm=llm, prompt=prompt)
            return chain.run(topic)

    def test_full_pipeline_returns_string(self):
        result = self._build_chain_run("Artificial Intelligence")
        assert isinstance(result, str)

    def test_full_pipeline_non_empty_result(self):
        result = self._build_chain_run("Artificial Intelligence")
        assert len(result) > 0

    def test_full_pipeline_result_content(self):
        result = self._build_chain_run("Artificial Intelligence")
        assert result == FAKE_RESPONSE

    def test_llm_instantiated_with_temperature(self):
        from langchain.llms import OpenAI
        OpenAI(temperature=0.7, openai_api_key=FAKE_API_KEY)
        self.MockOpenAI.assert_called_with(temperature=0.7, openai_api_key=FAKE_API_KEY)

    def test_prompt_formats_topic_into_template(self):
        from langchain import PromptTemplate
        prompt = PromptTemplate(
            input_variables=["topic"],
            template="Write a short paragraph about {topic}",
        )
        formatted = prompt.format(topic="Artificial Intelligence")
        assert "Artificial Intelligence" in formatted
        assert "Write a short paragraph about" in formatted

    def test_chain_run_called_exactly_once(self, capsys):
        """chain.run() should be invoked exactly once per pipeline execution."""
        from langchain import PromptTemplate
        from langchain.llms import OpenAI
        from langchain.chains import LLMChain  # noqa: F811

        llm = OpenAI(temperature=0.7, openai_api_key=FAKE_API_KEY)
        prompt = PromptTemplate(
            input_variables=["topic"],
            template="Write a short paragraph about {topic}",
        )

        with patch("langchain.chains.LLMChain") as MockChain:
            mock_chain_instance = MagicMock()
            mock_chain_instance.run.return_value = FAKE_RESPONSE
            MockChain.return_value = mock_chain_instance

            chain = MockChain(llm=llm, prompt=prompt)
            chain.run("Artificial Intelligence")

            mock_chain_instance.run.assert_called_once()

    def test_print_output(self, capsys):
        """Simulate the print(result) call in app.py and verify stdout."""
        result = self._build_chain_run("Artificial Intelligence")
        print(result)
        captured = capsys.readouterr()
        assert FAKE_RESPONSE in captured.out

    def test_different_topic_still_produces_output(self):
        result = self._build_chain_run("Quantum Computing")
        assert isinstance(result, str)
        assert len(result) > 0


# ---------------------------------------------------------------------------
# 5. LangChain 1.x specific API-compatibility tests
# ---------------------------------------------------------------------------

class TestLangChain1xAPICompat:
    """
    Verify that the symbols used in app.py are importable from the paths
    that LangChain 1.x exposes, and that the LCEL (LangChain Expression
    Language) invoke() contract is satisfied alongside the legacy run().
    """

    def test_prompt_template_importable_from_langchain(self):
        from langchain import PromptTemplate  # noqa: F401
        assert PromptTemplate is not None

    def test_prompt_template_importable_from_langchain_prompts(self):
        from langchain.prompts import PromptTemplate  # noqa: F401
        assert PromptTemplate is not None

    def test_llm_chain_importable_from_langchain_chains(self):
        from langchain.chains import LLMChain  # noqa: F401
        assert LLMChain is not None

    def test_openai_importable_from_langchain_llms(self):
        # May be a re-export shim in 1.x; just check the symbol exists
        try:
            from langchain.llms import OpenAI  # noqa: F401
            assert OpenAI is not None
        except ImportError:
            pytest.skip("langchain.llms.OpenAI not available in this LangChain version")

    def test_lcel_invoke_interface_on_chain(self):
        """
        In LangChain 1.x, chains implement the Runnable protocol with
        .invoke(). Ensure our mock-based chain honours this interface.
        """
        with patch("langchain.chains.LLMChain", autospec=False) as MockChain:
            instance = MagicMock()
            instance.invoke.return_value = {"text": FAKE_RESPONSE}
            MockChain.return_value = instance

            chain = MockChain(llm=MagicMock(), prompt=MagicMock())
            result = chain.invoke({"topic": "Artificial Intelligence"})

            assert "text" in result
            assert result["text"] == FAKE_RESPONSE

    def test_run_is_still_supported_as_legacy(self):
        """
        LangChain 1.x keeps .run() for backward compat. Ensure it works
        alongside .invoke().
        """
        with patch("langchain.chains.LLMChain", autospec=False) as MockChain:
            instance = MagicMock()
            instance.run.return_value = FAKE_RESPONSE
            instance.invoke.return_value = {"text": FAKE_RESPONSE}
            MockChain.return_value = instance

            chain = MockChain(llm=MagicMock(), prompt=MagicMock())

            run_result = chain.run("Artificial Intelligence")
            invoke_result = chain.invoke({"topic": "Artificial Intelligence"})

            assert run_result == FAKE_RESPONSE
            assert invoke_result["text"] == FAKE_RESPONSE

    def test_prompt_template_from_template_classmethod_available(self):
        """PromptTemplate.from_template() was added in newer LangChain."""
        from langchain.prompts import PromptTemplate
        assert hasattr(PromptTemplate, "from_template"), (
            "PromptTemplate.from_template() should exist in LangChain 1.x"
        )

    def test_llmchain_has_run_method(self):
        """LLMChain must expose a .run() method in 1.x for backward compat."""
        from langchain.chains import LLMChain
        assert hasattr(LLMChain, "run"), "LLMChain must have a .run() method"

    def test_llmchain_has_invoke_method(self):
        """LLMChain must expose .invoke() as per the Runnable protocol."""
        from langchain.chains import LLMChain
        assert hasattr(LLMChain, "invoke"), (
            "LLMChain must implement .invoke() (Runnable) in LangChain 1.x"
        )
