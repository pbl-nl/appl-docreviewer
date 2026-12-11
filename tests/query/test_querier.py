"""
Tests for query/querier.py
Uses a real (temporary) Chroma database and a real ConversationalRetrievalChain,
with offline fake embeddings and a fake chat model
"""
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_classic.chains.conversational_retrieval.base import ConversationalRetrievalChain
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.vectorstores import VectorStoreRetriever

import settings
import utils as ut
from ingest.vectorstore_creator import VectorStoreCreator
from query import querier as querier_module
from query.querier import Querier
from query.retriever_creator import RetrieverCreator

TEMPLATE = "Answer using the context.\nContext: {context}\nQuestion: {question}\nAnswer:"
COLLECTION = "docs"
DOCS = [
    Document(page_content="Paris is the capital of France.",
             metadata={"filename": "a.txt", "page_number": 1, "chunk": 0, "source": "p1-0", "title": "A"}),
    Document(page_content="Berlin is the capital of Germany.",
             metadata={"filename": "b.txt", "page_number": 1, "chunk": 0, "source": "p1-0", "title": "B"}),
]


@pytest.fixture(autouse=True)
def offline(monkeypatch, fake_embeddings):
    """Replace LLM and embeddings creation by fakes and fix the retriever settings not passed by Querier"""
    monkeypatch.setattr(querier_module, "load_dotenv", lambda **kwargs: None)
    state = {"responses": ["The answer."], "llm_calls": [], "embeddings_calls": []}

    class FakeLLMCreator:
        def __init__(self, llm_provider, llm_model):
            state["llm_calls"].append((llm_provider, llm_model))

        def get_llm(self):
            return FakeListChatModel(responses=state["responses"])

    class FakeEmbeddingsCreator:
        def __init__(self, embeddings_provider, embeddings_model):
            state["embeddings_calls"].append((embeddings_provider, embeddings_model))

        def get_embeddings(self):
            return fake_embeddings

    monkeypatch.setattr(querier_module, "LLMCreator", FakeLLMCreator)
    monkeypatch.setattr(querier_module, "EmbeddingsCreator", FakeEmbeddingsCreator)
    for name, value in {"MULTIQUERY": False, "RETRIEVER_WEIGHTS": [0.5, 0.5], "CHUNK_K_CHILD": 4,
                        "CHUNK_K_FOR_RERANK": 4}.items():
        monkeypatch.setattr(settings, name, value)
    return state


@pytest.fixture
def make_querier(offline):
    def _make_querier(responses=None, **kwargs) -> Querier:
        if responses is not None:
            offline["responses"] = responses
        params = {
            "llm_provider": "fake", "llm_model": "fake-llm", "embeddings_provider": "fake",
            "embeddings_model": "fake-embeddings", "retriever_type": "vectorstore", "rerank": False,
            "chain_name": "conversationalretrievalchain", "chain_type": "stuff", "chain_verbosity": False,
            "search_type": "similarity", "score_threshold": 0.5, "chunk_k": 2,
        }
        params.update(kwargs)
        return Querier(**params)
    return _make_querier


@pytest.fixture
def vecdb_folder(tmp_path, fake_embeddings):
    folder = str(tmp_path / "vecdb")
    VectorStoreCreator().get_vectorstore(fake_embeddings, COLLECTION, folder).add_documents(DOCS)
    return folder


@pytest.fixture
def retriever_creator_spy(monkeypatch):
    calls = []

    class SpyRetrieverCreator(RetrieverCreator):
        def __init__(self, **kwargs):
            calls.append(("init", kwargs))
            super().__init__(**kwargs)

        def get_retriever(self, search_filter=None):
            calls.append(("get_retriever", search_filter))
            return super().get_retriever(search_filter)

    monkeypatch.setattr(querier_module, "RetrieverCreator", SpyRetrieverCreator)
    return calls


# ---------- __init__ ----------
def test_init_takes_defaults_from_settings(monkeypatch, offline, fake_embeddings):
    defaults = {
        "LLM_PROVIDER": "openai", "LLM_MODEL": "gpt", "EMBEDDINGS_PROVIDER": "openai", "EMBEDDINGS_MODEL": "emb",
        "RETRIEVER_TYPE": "hybrid", "RERANK": True, "CHAIN_NAME": "conversationalretrievalchain",
        "CHAIN_TYPE": "stuff", "CHAIN_VERBOSITY": True, "SEARCH_TYPE": "mmr", "SCORE_THRESHOLD": 0.4, "CHUNK_K": 6,
    }
    for name, value in defaults.items():
        monkeypatch.setattr(settings, name, value)

    querier = Querier()

    assert (querier.llm_provider, querier.llm_model, querier.embeddings_provider, querier.embeddings_model,
            querier.retriever_type, querier.rerank, querier.chain_name, querier.chain_type,
            querier.chain_verbosity, querier.search_type, querier.score_threshold, querier.chunk_k) == tuple(
        defaults.values())
    assert offline["llm_calls"] == [("openai", "gpt")]
    assert offline["embeddings_calls"] == [("openai", "emb")]
    assert isinstance(querier.llm, FakeListChatModel)
    assert querier.embeddings is fake_embeddings
    assert querier.chat_history == []
    assert querier.vector_store is None
    assert querier.chain is None


def test_init_explicit_parameters_override_settings(make_querier, offline):
    querier = make_querier(search_type="mmr", chunk_k=9)

    assert querier.search_type == "mmr"
    assert querier.chunk_k == 9
    assert offline["llm_calls"] == [("fake", "fake-llm")]
    assert offline["embeddings_calls"] == [("fake", "fake-embeddings")]


def test_init_loads_env_file_from_settings_location(monkeypatch, make_querier):
    calls = []
    monkeypatch.setattr(querier_module, "load_dotenv", lambda **kwargs: calls.append(kwargs))

    make_querier()

    assert calls == [{"dotenv_path": os.path.join(settings.ENVLOC, ".env")}]


# ---------- make_chain ----------
def test_make_chain_with_template_string(make_querier, vecdb_folder):
    querier = make_querier()

    querier.make_chain(COLLECTION, vecdb_folder, TEMPLATE)

    assert querier.vector_store._collection.name == COLLECTION
    assert isinstance(querier.chain, ConversationalRetrievalChain)
    assert querier.chain.return_source_documents is True
    assert querier.chain.verbose is False
    assert querier.chain.combine_docs_chain.llm_chain.prompt.template == TEMPLATE
    assert isinstance(querier.chain.retriever, VectorStoreRetriever)
    assert querier.chain.retriever.search_kwargs == {"k": 2}


def test_make_chain_with_template_file(make_querier, vecdb_folder, tmp_path):
    template_file = tmp_path / "template.txt"
    template_file.write_text(TEMPLATE)
    querier = make_querier()

    querier.make_chain(COLLECTION, vecdb_folder, Path(template_file))

    assert querier.chain.combine_docs_chain.llm_chain.prompt.template == TEMPLATE


@pytest.mark.parametrize("template", ["", "   ", None])
def test_make_chain_without_template_raises(make_querier, vecdb_folder, template):
    with pytest.raises(ValueError, match="A QA template"):
        make_querier().make_chain(COLLECTION, vecdb_folder, template)


def test_make_chain_configures_retriever(make_querier, vecdb_folder, retriever_creator_spy):
    querier = make_querier(retriever_type="parent", rerank=False, search_type="mmr", score_threshold=0.3, chunk_k=5)

    querier.make_chain(COLLECTION, vecdb_folder, TEMPLATE, search_filter={"filename": "b.txt"})

    assert retriever_creator_spy == [
        ("init", {"vectorstore": querier.vector_store, "chunk_k": 5, "retriever_type": "parent", "rerank": False,
                  "search_type": "mmr", "score_threshold": 0.3}),
        ("get_retriever", {"filename": "b.txt"}),
    ]


def test_make_chain_with_unknown_chain_name_creates_no_chain(make_querier, vecdb_folder):
    querier = make_querier(chain_name="other")

    querier.make_chain(COLLECTION, vecdb_folder, TEMPLATE)

    assert querier.vector_store is not None
    assert querier.chain is None


# ---------- ask_question ----------
def test_ask_question_returns_answer_and_sources(make_querier, vecdb_folder):
    querier = make_querier(responses=["Paris."])
    querier.make_chain(COLLECTION, vecdb_folder, TEMPLATE)

    response = querier.ask_question("What is the capital of France?")

    assert response["answer"] == "Paris."
    assert sorted(doc.page_content for doc in response["source_documents"]) == sorted(
        doc.page_content for doc in DOCS)
    assert querier.chat_history == [HumanMessage(content="What is the capital of France?"),
                                    AIMessage(content="Paris.")]


def test_ask_question_with_search_filter_only_uses_filtered_sources(make_querier, vecdb_folder):
    querier = make_querier(responses=["Berlin."])
    querier.make_chain(COLLECTION, vecdb_folder, TEMPLATE, search_filter={"filename": "b.txt"})

    response = querier.ask_question("What is the capital?")

    assert [doc.metadata["filename"] for doc in response["source_documents"]] == ["b.txt"]


def test_follow_up_question_uses_chat_history(make_querier, vecdb_folder):
    # responses: answer 1, condensed standalone question, answer 2
    querier = make_querier(responses=["Paris.", "What is the capital of Germany?", "Berlin."])
    querier.make_chain(COLLECTION, vecdb_folder, TEMPLATE)
    querier.ask_question("What is the capital of France?")

    response = querier.ask_question("And of Germany?")

    assert response["answer"] == "Berlin."
    assert len(querier.chat_history) == 4
    assert querier.chat_history[2:] == [HumanMessage(content="And of Germany?"), AIMessage(content="Berlin.")]


def test_ask_question_passes_question_and_history_to_chain(make_querier):
    querier = make_querier()
    invocations = []
    querier.chain = SimpleNamespace(invoke=lambda inputs: invocations.append(
        {"question": inputs["question"], "chat_history": list(inputs["chat_history"])}) or {
        "answer": "An answer.", "source_documents": [DOCS[0]]})
    querier.chat_history = [HumanMessage(content="earlier"), AIMessage(content="reply")]

    response = querier.ask_question("Question?")

    assert invocations == [{"question": "Question?",
                            "chat_history": [HumanMessage(content="earlier"), AIMessage(content="reply")]}]
    assert response["answer"] == "An answer."


def test_ask_question_without_sources_answers_i_dont_know_in_question_language(monkeypatch, make_querier):
    querier = make_querier()
    querier.chain = SimpleNamespace(invoke=lambda inputs: {"answer": "Made up answer.", "source_documents": []})
    detected = []
    monkeypatch.setattr(querier_module.ut, "detect_language", lambda text: detected.append(text) or "nl")

    response = querier.ask_question("Wat is de hoofdstad?")

    assert detected == ["Wat is de hoofdstad?"]
    assert response["answer"] == ut.answer_idontknow("nl")
    assert querier.chat_history[-1] == AIMessage(content=ut.answer_idontknow("nl"))


@pytest.mark.filterwarnings("ignore:Relevance scores must be between 0 and 1")
def test_ask_question_below_score_threshold_answers_i_dont_know(make_querier, vecdb_folder):
    querier = make_querier(responses=["Made up answer."], search_type="similarity_score_threshold",
                           score_threshold=1.0)
    querier.make_chain(COLLECTION, vecdb_folder, TEMPLATE)
    question = "What is the capital of France?"

    response = querier.ask_question(question)

    assert response["source_documents"] == []
    assert response["answer"] == ut.answer_idontknow(ut.detect_language(question))


# ---------- clear_history ----------
def test_clear_history(make_querier):
    querier = make_querier()
    querier.chat_history = [HumanMessage(content="q"), AIMessage(content="a")]

    querier.clear_history()

    assert querier.chat_history == []


# ---------- get_meta_data_by_file_name ----------
def test_get_meta_data_by_file_name(make_querier, vecdb_folder):
    querier = make_querier()
    querier.make_chain(COLLECTION, vecdb_folder, TEMPLATE)

    assert querier.get_meta_data_by_file_name("b.txt") == DOCS[1].metadata


def test_get_meta_data_by_file_name_of_unknown_file_raises(make_querier, vecdb_folder):
    querier = make_querier()
    querier.make_chain(COLLECTION, vecdb_folder, TEMPLATE)

    with pytest.raises(IndexError):
        querier.get_meta_data_by_file_name("unknown.txt")
