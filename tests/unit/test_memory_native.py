"""Unit tests for native memory intelligence: extraction rules, classification defaults and
consolidation decisions."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from memory_service.config.constants import MemoryIntelligenceSettings
from memory_service.domain.context import MemoryExecutionContext
from memory_service.domain.enums import (
    DedupDecision,
    Lifetime,
    MemoryType,
    ObservationKind,
    Visibility,
)
from memory_service.domain.ids import content_hash
from memory_service.domain.observation import Observation, ProcessingHints
from memory_service.modules.memory.native import (
    NativeMemoryIntelligence,
    normalize,
    parse_date,
    self_description,
    split_clauses,
    split_sentences,
    strip_turn_prefix,
    tokens,
)
from memory_service.modules.memory.pipeline import build_memory, keys_for, scope_for

pytestmark = pytest.mark.unit

CTX = MemoryExecutionContext(tenant_id="acme", user_id="u1", workspace_id="ws1", thread_id="thr_1")
AGENT = CTX.model_copy(update={"agent_id": "planner", "agent_run_id": "run_1"})


def _obs(
    text: str, kind: ObservationKind = ObservationKind.MESSAGE, ctx=CTX, **hints
) -> Observation:
    return Observation(
        tenant_id=ctx.tenant_id,
        kind=kind,
        content=text,
        content_hash=content_hash(text),
        user_id=ctx.user_id,
        thread_id=ctx.thread_id,
        workspace_id=ctx.workspace_id,
        agent_id=ctx.agent_id,
        agent_run_id=ctx.agent_run_id,
        principal_id=ctx.principal_id,
        message_id="msg_1",
        hints=ProcessingHints(**hints),
    )


@pytest.fixture
def native() -> NativeMemoryIntelligence:
    return NativeMemoryIntelligence(MemoryIntelligenceSettings())


async def _extract(native, text, **kw):
    return [
        await native.classify(c, kw.get("ctx", CTX))
        for c in await native.extract(_obs(text, **kw), kw.get("ctx", CTX))
    ]


async def _said(native, text, **kw):
    """The message as said (``said``): with no model, all that is kept of it (ADR 0055)."""
    return [
        await native.classify(c, kw.get("ctx", CTX))
        for c in await native.said(_obs(text, **kw), kw.get("ctx", CTX))
    ]


def _extracted(cands):
    """Rule- or assist-extracted candidates only, without the verbatim turn.

    `keep_verbatim_turns` makes every substantive MESSAGE also produce an OBSERVATION copy
    of itself, so that a turn no rule could parse is still retrievable. These tests are
    about what extraction *understood*, which is a different question, and the guarantee
    they protect is unchanged: noise never becomes an asserted fact. A verbatim turn is an
    OBSERVATION, which DERIVED_MEMORY_TYPES excludes from supersession and reflection.
    """
    return [c for c in cands if c.category != "verbatim_turn"]


# --- text utilities --------------------------------------------------------------------


def test_text_utils() -> None:
    assert normalize("  My Timezone is CET. ") == "my timezone is cet"
    assert tokens("I prefer tabs over spaces.") == {"prefer", "tabs", "over", "spaces"}
    assert split_sentences("First one here. Second one there!\nThird line here. ok") == [
        "First one here.",
        "Second one there!",
        "Third line here.",
    ]
    assert split_clauses("My name is Amit and my timezone is CET") == [
        "My name is Amit",
        "my timezone is CET",
    ]


@pytest.mark.parametrize(
    "text,expected",
    [
        ("我住在北京。我的办公室在上海。", ["我住在北京。", "我的办公室在上海。"]),
        ("मैं दिल्ली में रहता हूँ। मेरा कार्यालय मुंबई में है।", ["मैं दिल्ली में रहता हूँ।", "मेरा कार्यालय मुंबई में है।"]),
        ("هل تعيش في القاهرة؟أنا أعيش في دبي.", ["هل تعيش في القاهرة؟", "أنا أعيش في دبي."]),
        ("🙂 !!! １２３", []),  # noqa: RUF001 — test fullwidth digits
    ],
)
def test_sentence_boundaries_preserve_substantive_non_latin_text(text, expected):
    assert split_sentences(text) == expected


@pytest.mark.parametrize(
    "text", ["我已婚。", "Evliyim.", "Je travaille.", "Estoy casado.", "Office closed."]
)
async def test_short_statements_survive_as_source_observations(native, text):
    assert split_sentences(text) == [text]
    candidates = await _said(native, text)
    retained = [candidate for candidate in candidates if candidate.category == "verbatim_turn"]
    assert len(retained) == 1
    assert retained[0].content == text
    assert retained[0].memory_type is MemoryType.OBSERVATION
    assert retained[0].evidence[0].message_id == "msg_1"


@pytest.mark.parametrize("text", ["ok", "Thanks!", "🙂 !!! \uff11\uff12\uff13", "我已婚\uff1f"])
async def test_short_retention_does_not_admit_known_noise_or_questions(native, text):
    assert await _extract(native, text) == []


@pytest.mark.parametrize("question", ["你住在哪里？", "هل تعيش في القاهرة؟"])  # noqa: RUF001
async def test_non_ascii_question_mark_does_not_create_a_fact(native, question):
    assert await _extract(native, question) == []
    assert split_clauses("We decided to use Postgres and Redis") == [
        "We decided to use Postgres and Redis"
    ]
    assert parse_date("as of 2026-09-01") == datetime(2026, 9, 1, tzinfo=UTC)
    assert parse_date("since September 2026") == datetime(2026, 9, 1, tzinfo=UTC)
    assert parse_date("in Q3 2026") == datetime(2026, 7, 1, tzinfo=UTC)
    assert parse_date("no date here") is None


def test_a_transcript_header_is_not_part_of_the_first_sentence() -> None:
    # Sentences split on .!? alone, so a forwarded chat line's header stays glued to the
    # first sentence of the turn and every rule anchored at ^ - the fact pattern's subject,
    # "please always/never", "decision:", the chit-chat filter - misses it.
    assert strip_turn_prefix("[1:56 pm on 8 May, 2023] Caroline: I moved to Paris.") == (
        "I moved to Paris."
    )
    assert strip_turn_prefix("[2023-05-08] we shipped it") == "we shipped it"
    assert split_sentences(
        "[1:56 pm on 8 May, 2023] Caroline: Thanks for that. I moved to Paris."
    ) == ["Thanks for that.", "I moved to Paris."]
    assert strip_turn_prefix("[1:56 pm on 8 May, 2023] Mary Jane Smith: hello there") == (
        "hello there"
    )
    # a prefix this module understands is not a header and must survive
    assert strip_turn_prefix("Decision: ship it on Friday") == "Decision: ship it on Friday"
    assert strip_turn_prefix("no header at all") == "no header at all"


def test_a_header_eats_neither_a_caption_nor_the_first_clause_of_prose() -> None:
    # An image caption is bracketed like a header and, for ten answerable LoCoMo questions,
    # holds the only copy of the answer. A digit in the bracket is not enough to tell the
    # two apart: a caption counts things and names model years.
    for caption in (
        "[Shared an image of a dog: a labrador on a beach]",
        "[Shared an image: 2 dogs]",
        "[Shared an image of 2 women: two women smiling]",
        "[Shared an image of a 2018 car: a red mustang]",
    ):
        assert strip_turn_prefix(caption) == caption
    # After a real header the speaker is a name, so ordinary prose that happens to contain a
    # colon keeps its first clause - the subject, the place and the fact all live there.
    assert strip_turn_prefix("[8 May, 2023] I moved to Paris: it was great.") == (
        "I moved to Paris: it was great."
    )
    assert strip_turn_prefix("[2023-05-08] Caroline: I moved to Paris: it was great.") == (
        "I moved to Paris: it was great."
    )


# --- extraction ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "mtype", "predicate", "obj"),
    [
        ("My timezone is Europe/Berlin.", MemoryType.USER, "timezone", "europe/berlin"),
        ("My name is Amit.", MemoryType.USER, "name", "amit"),
        ("Call me Ricky.", MemoryType.PREFERENCE, "name", "ricky"),
        ("I work at ACME Corp.", MemoryType.USER, "works_at", "acme corp"),
        ("I'm a staff engineer at ACME.", MemoryType.USER, "role", "staff engineer at acme"),
        ("I prefer concise answers.", MemoryType.PREFERENCE, "prefers", "concise answers"),
        ("I don't like verbose output.", MemoryType.PREFERENCE, "dislikes", "verbose output"),
        (
            "I'd rather source eggs from a farm within 100 miles.",
            MemoryType.PREFERENCE,
            "prefers",
            "source eggs",
        ),
        ("We would rather pay by invoice.", MemoryType.PREFERENCE, "prefers", "pay by invoice"),
        ("My favourite editor is neovim.", MemoryType.PREFERENCE, "favourite_editor", "neovim"),
        ("Please never use emojis.", MemoryType.PREFERENCE, "rule", "never use emojis"),
        ("We decided to use PostgreSQL.", MemoryType.SEMANTIC, "decided", "use postgresql"),
        (
            "Revenue was EUR 412 million in FY26.",
            MemoryType.SEMANTIC,
            "was",
            "eur 412 million in fy26",
        ),
    ],
)
async def test_extraction_rules(native, text, mtype, predicate, obj) -> None:
    cands = await _extract(native, text)
    [c] = _extracted(cands)
    assert c.memory_type is mtype and c.predicate == predicate and c.object == obj
    assert c.evidence[0].message_id == "msg_1" and c.evidence[0].source_type == "message"
    # the turn as said is the provider's ``said`` (with no model, all that a person's message
    # keeps: ADR 0055), with the same source; the rules' reading carries none of it
    assert [v for v in cands if v.category == "verbatim_turn"] == []
    turns = await _said(native, text)
    assert [(v.content, v.evidence[0].message_id) for v in turns] == [(text, "msg_1")]


async def test_extraction_skips_noise_and_questions(native) -> None:
    for text in ("What is my timezone?", "Thanks!", "ok", "it was a long day and nothing worked"):
        assert _extracted(await _extract(native, text)) == [], text
    assert await _extract(native, "My timezone is CET.", skip_extraction=True) == []


async def test_extraction_kinds_and_temporal(native) -> None:
    tool = await _extract(native, "{'rows': 3}", kind=ObservationKind.TOOL_RESULT, ctx=AGENT)
    assert tool[0].memory_type is MemoryType.TOOL and tool[0].lifetime is Lifetime.SHORT_TERM
    assert tool[0].visibility is Visibility.RUN  # AGENT carries a run id
    agent = await _extract(
        native, "Draft plan: split by region.", kind=ObservationKind.AGENT_RESULT, ctx=AGENT
    )
    assert agent[0].memory_type is MemoryType.AGENT and agent[0].subject == "agent:planner"
    decision = await _extract(
        native, "Go with Qdrant for retrieval.", kind=ObservationKind.DECISION
    )
    assert decision[0].predicate == "decided" and decision[0].subject == "thread:thr_1"
    # a decision the user recorded is theirs: it follows them out of the thread it was made in
    assert decision[0].visibility is Visibility.USER and decision[0].importance == 0.8
    tz = await _extract(native, "Actually, my timezone is now America/New_York since 2026-09-01.")
    assert tz[0].negates_prior and tz[0].valid_from == datetime(2026, 9, 1, tzinfo=UTC)
    assert tz[0].object == "america/new_york"
    task = await _extract(native, "Remind me to follow up with legal by Friday.")
    assert task[0].memory_type is MemoryType.TASK and task[0].lifetime is Lifetime.SHORT_TERM
    event = await _extract(native, "Yesterday the deploy failed because of a missing migration.")
    assert event[0].memory_type is MemoryType.EPISODIC
    multi = await _extract(native, "My name is Amit and my timezone is CET. I prefer tea.")
    assert [c.predicate for c in _extracted(multi)] == ["name", "timezone", "prefers"]
    # the rules read no turn: the turn as said is ``said``'s, in a thread and out of one
    assert "said" not in [c.predicate for c in multi]
    threadless = CTX.model_copy(update={"thread_id": None})
    loose = await _said(
        native, "My name is Amit and my timezone is CET. I prefer tea.", ctx=threadless
    )
    assert [c.predicate for c in loose] == ["said"]
    proc = await _extract(
        native, "To deploy the API, run make release and then check the dashboard."
    )
    assert proc[0].memory_type is MemoryType.PROCEDURAL and proc[0].lifetime is Lifetime.LONG_TERM
    assert proc[0].subject.startswith("workspace:") and proc[0].category == "procedure"
    runbook = await _extract(native, "The runbook for outages is to page the on-call lead first.")
    assert runbook[0].memory_type is MemoryType.PROCEDURAL


async def test_classification_defaults_and_hints(native) -> None:
    pref = (await _extract(native, "I prefer tea."))[0]
    assert pref.visibility is Visibility.USER and pref.lifetime is Lifetime.LONG_TERM
    fact = (await _extract(native, "The billing service runs on Cloud Run."))[0]
    # what the user says follows the user, inside a thread or not
    assert fact.visibility is Visibility.USER
    no_thread = CTX.model_copy(update={"thread_id": None})
    fact2 = (await _extract(native, "The billing service runs on Cloud Run.", ctx=no_thread))[0]
    assert fact2.visibility is Visibility.USER
    # scope anchors follow the type
    assert scope_for(pref, CTX).level.value == "USER"
    assert scope_for(fact, CTX).level.value == "THREAD"
    agent_note = (
        await _extract(native, "Draft plan.", kind=ObservationKind.AGENT_RESULT, ctx=AGENT)
    )[0]
    assert scope_for(agent_note, AGENT).level.value == "AGENT"
    # The author is in the audience of what they wrote, so that losing a membership does not
    # lose access to it - except PRIVATE, where the author IS the audience, and except
    # THREAD, where it made the thread key dead weight: the author matched from any thread,
    # so a memory scoped to one conversation was readable in all of them. The author reaches
    # this row through the thread grant now, which the write itself creates.
    assert keys_for(scope_for(fact, CTX), Visibility.THREAD, CTX) == ["thread:acme/thr_1"]
    # USER: that user (and every agent acting for them) in any thread, and its author
    assert keys_for(scope_for(fact, CTX), fact.visibility, CTX) == [
        "user:acme/u1",
        "principal:acme/user:u1",
    ]
    assert keys_for(scope_for(agent_note, AGENT), Visibility.PRIVATE, AGENT) == [
        "principal:acme/agent:u1/planner"
    ]
    now = datetime.now(UTC)
    mem = build_memory(agent_note, AGENT, now=now)
    assert mem.system_metadata["expires_at"] is not None  # SHORT_TERM
    assert build_memory(pref, CTX, now=now).system_metadata["expires_at"] is None


# --- consolidation ------------------------------------------------------------------------


async def _read(native, text: str):
    """What the rules read of ``text`` and the turn as said, last."""
    return [*await _extract(native, text), *await _said(native, text)]


async def _consolidate(native, existing_text: str, incoming_text: str):
    now = datetime.now(UTC)
    existing = [build_memory(c, CTX, now=now) for c in await _read(native, existing_text)]
    cand = (await _read(native, incoming_text))[0]
    return await native.consolidate(cand, existing, CTX), existing


@pytest.mark.parametrize(
    ("existing", "incoming", "decision"),
    [
        ("My timezone is CET.", "my timezone is CET", DedupDecision.REINFORCE),
        ("My timezone is CET.", "My timezone is PST.", DedupDecision.SUPERSEDE),
        ("I prefer tabs.", "I prefer dark mode.", DedupDecision.CREATE),
        ("I prefer tabs over spaces.", "I prefer spaces instead of tabs.", DedupDecision.SUPERSEDE),
        ("The service costs 400 USD.", "The service costs 4000 USD.", DedupDecision.CREATE),
        ("I like verbose output.", "I don't like verbose output.", DedupDecision.CREATE),
        ("We decided to use Postgres.", "We decided to ship on Friday.", DedupDecision.CREATE),
        # a code differs (and the number they share does not make them one statement)
        (
            "Always put the work order number in the email subject, prefixed with WO-E3.",
            "Always put the work order number in the email subject, prefixed with WO-K3.",
            DedupDecision.CREATE,
        ),
        (
            "Reorder PX-90 when stock drops.",
            "Reorder PX-91 when stock drops.",
            DedupDecision.CREATE,
        ),
    ],
)
async def test_consolidation_decisions(native, existing, incoming, decision) -> None:
    outcome, existing_mems = await _consolidate(native, existing, incoming)
    assert outcome.decision is decision, outcome.reason
    if decision is not DedupDecision.CREATE:
        assert outcome.target_memory_id == existing_mems[0].memory_id


async def test_consolidation_ignores_non_current_and_empty(native) -> None:
    outcome, existing = await _consolidate(native, "My timezone is CET.", "My timezone is CET.")
    assert outcome.decision is DedupDecision.REINFORCE
    from memory_service.domain.enums import TemporalStatus

    existing[0].temporal = existing[0].temporal.model_copy(
        update={"status": TemporalStatus.SUPERSEDED}
    )
    cand = (await _extract(native, "My timezone is CET."))[0]
    assert (await native.consolidate(cand, existing, CTX)).decision is DedupDecision.CREATE
    assert (await native.consolidate(cand, [], CTX)).decision is DedupDecision.CREATE


async def test_an_imperative_is_short_lived_and_a_restated_one_is_not(native) -> None:
    """Instructions stop being durable user facts, without a new memory type.

    An integrator reported that "Do not invent a sales number" and "Do not invent versions"
    were stored as PREFERENCE / visibility=USER / predicate=instruction, and so followed
    their author into every later thread at full ranking weight. They are right that those
    are turn instructions, not facts about a person.

    But "always answer in metric units" matches the same pattern and IS durable, and no
    regex separates them from one sentence. So the lever is durability, not classification:
    every imperative starts SHORT_TERM - a seven-day clock and 0.65 ranking weight instead
    of LONG_TERM's 1.0 - and restating one renews it. What gets repeated survives; what was
    scoped to one task lapses on its own.
    """
    for text in ("Do not invent a sales number.", "Stop adding emojis.", "Keep it short."):
        cand = (await _extract(native, text))[0]
        assert cand.predicate == "instruction", text
        assert cand.lifetime is Lifetime.SHORT_TERM, f"{text} must not be durable on sight"
    # ...unless the sentence itself says it is standing: see the standing-rule test below

    # a real preference is untouched: it states something about the person, not the task
    pref = (await _extract(native, "I prefer concise answers."))[0]
    assert pref.memory_type is MemoryType.PREFERENCE
    assert pref.lifetime is Lifetime.LONG_TERM, "stating a preference is not an imperative"


@pytest.mark.parametrize("generated_kind", ["contextual_fact", "assisted", "reflection", "llm"])
@pytest.mark.parametrize("generated_first", [False, True])
@pytest.mark.parametrize("same_text", [False, True])
async def test_generated_rewrite_cannot_merge_into_source(
    native, generated_first, same_text, generated_kind
):
    from memory_service.domain.evidence import EvidenceRef
    from memory_service.ports.intelligence import MemoryCandidate

    source = MemoryCandidate(
        content="Omar postponed the dashboard until Friday.",
        memory_type=MemoryType.SEMANTIC,
        lifetime=Lifetime.LONG_TERM,
        visibility=Visibility.USER,
        category="event",
        evidence=[
            EvidenceRef(
                source_type="message", source_id="msg_source", observed_at=datetime.now(UTC)
            )
        ],
    )
    generated = source.model_copy(
        update={
            "category": generated_kind,
            "provider": "llm" if generated_kind == "llm" else "external",
            "content": source.content if same_text else source.content + " after approval.",
        }
    )
    previous, incoming = (generated, source) if generated_first else (source, generated)
    stored = build_memory(previous, CTX, now=datetime.now(UTC))
    result = await native.consolidate(incoming, [stored], CTX)
    assert result.decision == DedupDecision.CREATE


@pytest.mark.parametrize(
    "text",
    [
        "Never suggest recipes with cilantro.",
        "Always write code in Python with strict type hinting.",
        "Please always cc my manager on invoices.",
        "Don't ever book red-eye flights.",
        "From now on, reply in German.",
        "In the future, send the summary as bullet points.",
    ],
)
async def test_a_standing_rule_is_durable_on_sight(native, text: str) -> None:
    """A rule that says it is standing ("always", "never", "from now on") is kept as a lasting
    preference the user profile is built from, not a seven-day instruction."""
    [cand] = await _extract(native, text)
    assert cand.predicate == "rule" and cand.category == "rule", text
    assert cand.memory_type is MemoryType.PREFERENCE
    assert cand.lifetime is Lifetime.LONG_TERM, f"{text} must outlive the task"
    assert cand.object and "please" not in cand.object.lower()


@pytest.mark.parametrize(
    ("text", "place"),
    [
        ("I moved to Austin.", "austin"),
        ("I've just moved to New York City last month.", "new york city"),
        ("I relocated to Berlin, Germany.", "berlin, germany"),
        ("I moved back to Seattle in May.", "seattle"),
        ("I moved to The Hague.", "the hague"),
        ("I live in Seattle.", "seattle"),
    ],
)
async def test_moving_somewhere_is_where_the_user_lives(native, text: str, place: str) -> None:
    [cand] = [c for c in await _extract(native, text) if c.predicate == "lives_in"]
    assert cand.memory_type is MemoryType.USER and cand.lifetime is Lifetime.LONG_TERM
    assert (cand.object or "").lower() == place


@pytest.mark.parametrize(
    "text",
    ["I moved to a new team.", "I moved to the marketing team.", "I moved to another desk."],
)
async def test_moving_to_something_that_is_not_a_place_is_not_a_home(native, text: str) -> None:
    assert not [c for c in await _extract(native, text) if c.predicate == "lives_in"]


@pytest.mark.parametrize(
    "text",
    [
        "I care about high-ROS styles with short WOS.",
        "From now on, permanently prefer weekly summaries.",
        "Mir ist eine kurze Lieferzeit wichtig.",
        "Me importan los estilos con ROS alto.",
        "يهمني المخزون المنخفض.",
        "मुझे कम स्टॉक की परवाह है।",
    ],
)
async def test_what_a_user_cares_about_is_a_lasting_preference(native, text):
    found = [c for c in await native.extract(_obs(text), CTX) if c.category == "preference"]
    assert found and found[0].lifetime is Lifetime.LONG_TERM


@pytest.mark.parametrize(
    "text",
    [
        "I manage to sleep well.",
        "Do I care about store 4779?",
        # what one manages or simply prefers changes (a role, a choice): kept as the turn,
        # which a later one replaces (ADR 0038); a lasting preference would never be replaced
        "I manage store 4779.",
        "Ich leite die Filiale 4779.",
        "Dirijo la tienda 4779.",
        "Prefiero las alertas por Slack y trabajo con la hora de Lisboa.",
        "أدير المتجر 4779.",
        "मैं स्टोर 4779 संभालता हूँ।",
    ],
)
async def test_managing_preferring_and_a_question_are_no_lasting_preference(native, text):
    found = await native.extract(_obs(text), CTX)
    assert not [c for c in found if c.category == "preference" and c.predicate == "cares_about"]
    if "?" not in text:
        assert [c for c in await native.said(_obs(text), CTX) if c.category == "verbatim_turn"]


@pytest.mark.parametrize(
    "text",
    [
        "Our whole team runs Linux laptops now.",
        "Our accounts are kept in GBP.",
        "We are a three-person bakery in Leeds.",
        "I'm a field engineer for hospital imaging equipment.",
        "My crew works weekends only.",
        "Unser ganzes Team arbeitet mit Linux-Laptops.",
        "Wir sind eine kleine Bäckerei in Leeds.",
        "Nuestras cuentas están en libras.",
        "Somos una panadería de tres personas.",
        "فريقنا كله يستخدم حواسيب لينكس.",
        "نحن مخبز صغير في ليدز.",
        "हमारी पूरी टीम लिनक्स लैपटॉप इस्तेमाल करती है।",
        "हम लीड्स में एक छोटी बेकरी हैं।",
    ],
)
async def test_what_the_user_says_of_their_own_setup_is_a_self_description(native, text) -> None:
    """The rules' reading of a self-description (what an event or feedback still goes
    through); a person's message is kept as said with no such mark (ADR 0055)."""
    assert self_description(text, native.labeller.lexical(text))
    assert not any(c.self_description for c in await native.said(_obs(text), CTX))


@pytest.mark.parametrize(
    "text",
    [
        "Can you check whether our accounts are in GBP?",  # a question
        "Never send me PDFs.",  # a rule
        "Log that the night crew finished the freezer reset.",  # a request
        "The supplier shipped the order late.",  # not about the user
        "Our supplier shipped the order late again.",  # an event, not a setup
        "اتصلنا بالمورد وتأخرت الشحنة مرة أخرى.",  # an event: "we called the supplier"
    ],
)
async def test_questions_rules_requests_and_events_are_no_self_description(native, text) -> None:
    assert not self_description(text, native.labeller.lexical(text))
    assert not any(c.self_description for c in await _extract(native, text))


# ------------------------------------------------- the turn as said, for another reader


async def test_the_turn_as_said_is_kept_whatever_a_pattern_would_read(native) -> None:
    """A standing rule in one sentence: the patterns' reading holds the words for good and
    keeps no turn beside it; for another reader (the model) the turn is there, and it is no
    rule and says nothing of its speaker - that is that reader's to say."""
    rule = "Always answer in German."
    assert [c.category for c in await native.extract(_obs(rule), CTX)] == ["rule"]
    [turn] = await native.said(_obs(rule), CTX)
    assert (turn.category, turn.content) == ("verbatim_turn", rule)
    assert turn.statement_kind is None and not turn.standing_instruction
    assert turn.said_by_user and turn.follows_user
    [setup] = await native.said(_obs("Our books are in EUR."), CTX)
    assert not setup.self_description


async def test_the_turn_as_said_carries_the_change_it_makes_to_what_was_said() -> None:
    """A correction is read off the turn by the replacement of earlier statements and by the
    search, so it stays on it - beside a rule in the same message, which does not."""
    from memory_service.domain.enums import StatementKind

    native = NativeMemoryIntelligence(MemoryIntelligenceSettings())
    [turn] = await native.said(_obs("No, our system was updated. Always use /shrinkage."), CTX)
    assert turn.statement_kind is StatementKind.CORRECTION


@pytest.mark.parametrize(
    "observation",
    [
        _obs("What time is it?"),  # nothing said: only a question
        _obs("   "),
        _obs("I moved to Pune.", skip_extraction=True),
        _obs("Thinking: check the stock first.").model_copy(
            update={"custom_metadata": {"role": "assistant"}}  # an agent's own words
        ),
        _obs("Stock check returned 95 units.", kind=ObservationKind.EVENT),  # not a message
    ],
)
async def test_nothing_is_said_where_no_turn_is_kept(native, observation) -> None:
    assert await native.said(observation, CTX) == []
