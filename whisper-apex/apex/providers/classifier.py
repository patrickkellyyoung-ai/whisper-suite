"""Deterministic task classification for Whisper APEX (APEX-021).

Classifies a user prompt into one of six task categories used for model routing:

    coding        write / fix / explain / review software
    research      find out, compare, survey, look up facts and sources
    planning      plans, roadmaps, schedules, breaking work into steps
    reasoning     math, logic, proofs, puzzles, step-by-step problem solving
    writing       drafting or editing prose (emails, essays, stories, copy)
    computer_use  operating a computer: clicking, typing, opening apps, browsing

The classifier is a transparent weighted-signal model - no network, no randomness, no model call:

* every category owns a lexicon of named signals (regex + weight); each distinct signal counts once, and
  repeated hits of the same signal are capped, so a long prompt cannot win by repetition;
* the winner is the highest total; exact ties break by a fixed ``PRIORITY`` order (documented, never hash/set order);
* ``confidence`` = winner share of all evidence, ``margin`` = winner minus runner-up, and ``ambiguous`` is set when
  the margin is small so a router can fall back to a general model;
* a prompt with no evidence at all returns ``category=None`` with confidence 0.0 instead of guessing
  (or the caller's ``default``).

The same prompt always yields the same result, in any process, regardless of PYTHONHASHSEED.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable, Optional, Sequence

from apex.contracts import ApexError, ChatMessage


class TaskCategory(str, Enum):
    CODING = "coding"
    RESEARCH = "research"
    PLANNING = "planning"
    REASONING = "reasoning"
    WRITING = "writing"
    COMPUTER_USE = "computer_use"


# Tie-break order when two categories score exactly the same. Rationale: actions on the machine and code are the
# most specific intents; planning/research are broader; writing is the most generic "do something with words".
PRIORITY: tuple[TaskCategory, ...] = (
    TaskCategory.COMPUTER_USE,
    TaskCategory.CODING,
    TaskCategory.REASONING,
    TaskCategory.PLANNING,
    TaskCategory.RESEARCH,
    TaskCategory.WRITING,
)

AMBIGUITY_MARGIN = 1.5          # winner within this many points of the runner-up -> ambiguous
MAX_PROMPT_CHARS = 200_000
MAX_HITS_PER_SIGNAL = 1         # each distinct signal contributes once; breadth of evidence, not repetition


@dataclass(frozen=True)
class Signal:
    name: str
    pattern: "re.Pattern[str]"
    weight: float


def _sig(name: str, regex: str, weight: float) -> Signal:
    return Signal(name, re.compile(regex, re.IGNORECASE), weight)


_LANGS = (r"python|javascript|typescript|java|c\+\+|c#|rust|golang|ruby|php|swift|kotlin|scala|perl|lua|haskell|sql|bash|"
          r"powershell|html|css|react|vue|angular|node\.?js|django|flask|fastapi|numpy|pandas|pytorch|tensorflow|docker|"
          r"kubernetes|terraform|git|regex|regexp|json|yaml|graphql|api|rest api|endpoint|http|cuda|assembly")
_EXT = r"py|js|ts|tsx|jsx|java|cpp|cc|hpp|c|h|rs|go|rb|php|cs|sql|sh|ps1|html|css|json|yaml|yml|toml|ini|xml"

LEXICON: dict[TaskCategory, tuple[Signal, ...]] = {
    TaskCategory.CODING: (
        _sig("code_fence", r"```", 4.0),
        _sig("code_file", rf"\b[\w\-./\\]+\.(?:{_EXT})\b", 3.0),
        _sig("call_syntax", r"\b[A-Za-z_]\w*\([^)\n]*\)", 2.0),
        _sig("language_or_framework", rf"(?<![\w.])(?:{_LANGS})(?![\w])", 2.5),
        _sig("code_noun", r"\b(?:functions?|methods?|classes|class definition|variables?|loops?|arrays?|dictionary|hash ?map|"
                          r"algorithms?|data structures?|recursion|pointers?|threads?|async|callbacks?|lambda|decorator|"
                          r"snippet|source code|codebase|repo(?:sitory)?|script|programming|module|package|library|dependency|"
                          r"dependencies|compiler|interpreter|syntax|runtime|database|schema|migration|query|queries|"
                          r"endpoints?|webhook|middleware|frontend|backend|unit tests?|test cases?|pytest|jest|ci pipeline|"
                          r"pull request|merge conflict|commit|branch|lint(?:er)?|type ?hints?|stack ?trace|traceback|"
                          r"segfault|null pointer|memory leak|race condition|deadlock|off-by-one)\b", 2.0),
        _sig("code_verb", r"\b(?:refactor|debug|compile|deploy|implement|optimi[sz]e (?:the )?(?:code|query|function)|"
                          r"fix (?:the |this |my )?(?:bug|error|crash|exception|test)|"
                          r"throws? (?:an? )?\w*(?:error|exception)|raises? (?:an? )?\w*(?:error|exception)|"
                          r"parse|serialize|deserialize|instantiate|import)\b", 2.0),
        _sig("build_software", r"\b(?:build|create|make|write|implement|develop|code|generate|port|convert|translate) (?:me |us )?(?:a|an|the|this|that|my) "
                               r"(?:\w+[- ]){0,4}?(?:tool|app|application|bot|service|api|website|web ?app|plugin|extension|library|server|client|"
                               r"parser|scraper|crawler|game|program|script|cli|utility|daemon|driver|widget|component|workflow|pipeline|"
                               r"function|method|class|module|query|regex|schema|dockerfile|makefile|one-?liner)\b", 2.5),
        _sig("tooling_phrase", r"\b(?:cli tool|command[- ]line (?:tool|app|program)|in (?:go|golang|rust|c|c\+\+|java|python)\b(?! (?:days|weeks|months))|"
                               r"github actions|ci/cd|eslint|prettier|webpack|vite|gradle|maven|cmake|kubectl|nginx|redis|postgres|mysql|sqlite|mongodb)\b", 2.5),
        _sig("error_text", r"\b\w*(?:Error|Exception)\b:|\berror:|\bundefined is not|\bcannot read propert|\bsegmentation fault|\b(?:hangs|never resolves|flaky|crashes on)\b", 3.0),
        _sig("shell_command", r"(?:^|\n|\$\s*|`)\s*(?:pip3?|npm|npx|yarn|cargo|git|docker|pytest|cmake|gcc|g\+\+|node|python3?|"
                              r"make (?:install|build|test|clean|all|check|run))\s+\S+|\b(?:pip|npm|yarn|cargo) (?:install|run|add|build)\b", 2.5),
    ),
    TaskCategory.RESEARCH: (
        _sig("research_verb", r"\b(?:research|investigate|look ?up|find out|dig into|survey (?:of|the)|literature review|"
                              r"fact[- ]check|verify (?:that|whether|if)|find (?:me )?(?:sources|papers|studies|articles|data))\b", 3.0),
        _sig("sources", r"\b(?:sources?|citations?|cite|references?|peer[- ]reviewed|journals?|papers?|studies|"
                        r"(?:a|the|one|this|that|recent|new|clinical|cohort|pilot|case) study|"
                        r"evidence|statistics|data on|whitepapers?|publications?)\b", 2.0),
        _sig("which_superlative", r"^\s*(?:which|what) (?:\w+ ){0,4}?(?:have|has|is|are|was|were|had)\b.{0,60}\b(?:most|highest|lowest|"
                                  r"largest|biggest|smallest|best|worst|first|oldest|fastest|richest)\b", 2.0),
        _sig("factual_wh", r"^\s*(?:who|when|where)\b(?!.{0,30}\b(?:should|can|could|would|do i|do we)\b)", 2.5),
        _sig("factual_question", r"^\s*(?:what|which) (?:is|are|was|were|did|does|do|happened)\b|"
                                 r"\b(?:history of|origin of|origins of|background (?:on|of)|overview of|"
                                 r"state of the art|latest (?:news|developments|research|findings)|current state of)\b", 2.5),
        _sig("comparison", r"\b(?:compare|comparison|versus|vs\.?|differences? between|pros and cons|advantages and disadvantages|"
                           r"how (?:does|do|is|are) (?:\w+ ){1,5}?differ(?:ent)?)\b", 2.0),
        _sig("market_trend", r"\b(?:market (?:size|share|trends?|analysis)|trends?|competitors?|industry|adoption rate|"
                             r"top \d+|best (?:\w+ ){0,2}(?:tools|options|alternatives|providers))\b", 1.5),
        _sig("explain_topic", r"\b(?:explain|tell me about|describe|what does \w+ mean|how does \w+(?: \w+)? work)\b", 1.0),
        _sig("causal_history", r"\b(?:what caused|what led to|causes? of|reasons? (?:for|behind)|why did (?:the |a )?\w+(?: \w+){0,3} "
                               r"(?:fall|collapse|start|begin|end|fail|happen|decline|rise)|effects? of|impacts? of|consequences of|"
                               r"health effects|side effects)\b", 2.5),
        _sig("find_information", r"\b(?:find|get|gather|collect|pull up|give me) (?:me |us )?(?:\w+ ){0,3}?(?:reports?|news|information|facts|figures|"
                                 r"background|details|data|numbers|articles|coverage|reviews)\b|"
                                 r"\b(?:tell me )?what(?:'s| is) (?:currently )?(?:known|reported|said)\b|\bknown about\b", 2.5),
        _sig("population_facts", r"\b(?:how (?:many|much) (?:people|residents|species|countries|cities)|population of|"
                                 r"how (?:big|large|old|tall|long|far|fast) is|how fast is .{1,30} growing)\b", 2.5),
        _sig("who_were_what_are", r"^\s*(?:who|what) (?:were|are) (?:the )?(?:main|key|major|leading|top|biggest|first)\b|"
                                  r"\b(?:main|key|major|leading) (?:figures|players|explanations|theories|causes|arguments|schools|proponents)\b", 2.5),
    ),
    TaskCategory.PLANNING: (
        _sig("plan_noun", r"\b(?:plan|planning|roadmap|itinerary|agenda|schedule|timeline|milestones?|strategy|"
                          r"game ?plan|blueprint|action plan|project plan|workplan|rollout|launch plan|migration plan)\b", 3.0),
        _sig("planning_verbs", r"\b(?:plan out|map out|lay out|outline (?:a|the|my) (?:plan|approach|steps|strategy)|"
                               r"break (?:this |it |the \w+ )?down into|prioriti[sz]e|organi[sz]e (?:my|our|the)|"
                               r"sequence|allocate|budget (?:for|my|our)|set (?:up )?(?:goals|okrs|deadlines))\b", 2.5),
        _sig("planning_artifacts", r"\b(?:to-?do list|checklist|backlog|sprints?|phases?|okrs?|kpis?|deadlines?|"
                                   r"next steps|action items|workstreams?|dependencies between tasks|gantt)\b", 2.5),
        _sig("approach_question", r"\b(?:how should (?:i|we) (?:approach|tackle|structure|organi[sz]e|start)|"
                                  r"what(?:'s| is) the best way to (?:organi[sz]e|structure|tackle|schedule)|"
                                  r"where (?:should|do) (?:i|we) start)\b", 2.5),
        _sig("steps_to", r"\b(?:steps (?:to|for|needed)|step[- ]by[- ]step (?:plan|guide|process|approach))\b", 1.5),
        _sig("time_allocation", r"\b(?:divide|split|balance|allocate|spread|budget|juggle|fit in|make time for) (?:my|our|the|your)? ?(?:\w+ ){0,2}"
                                r"(?:time|hours|days|week|energy|attention|effort|resources|capacity|workload)\b|"
                                r"\btime between\b|\bhow (?:much|many hours) (?:time )?(?:should|can) (?:i|we) (?:spend|devote|give)\b", 2.5),
        _sig("rollout_sequencing", r"\b(?:sequenc(?:e|ing)|cut ?over|rollout|roll out|phase(?:d|s)?|stage(?:d)? (?:rollout|release|migration)|"
                                   r"onboarding (?:program|plan|process|schedule)|first (?:30|60|90|100) days|30-60-90|dependencies|"
                                   r"critical path|handoff plan|transition plan|go-live|no downtime|without downtime)\b", 2.5),
        _sig("design_a_program", r"\b(?:design|create|build|draw up|put together|come up with|develop) (?:me |us )?(?:a|an|the) (?:\w+ ){0,3}?"
                                 r"(?:program|curriculum|syllabus|regimen|routine|schedule|framework|process|approach|strategy|plan|roadmap|calendar)\b", 2.0),
        _sig("routines", r"\b(?:(?:daily|weekly|morning|evening|bedtime|workout|study) routine|routine|time[- ]management|"
                         r"work-?life balance|meal prep|training (?:plan|program|schedule)|month[- ]by[- ]month|week[- ]by[- ]week)\b", 2.5),
    ),
    TaskCategory.REASONING: (
        _sig("proof_math", r"\b(?:prove|proof|theorem|lemma|corollary|derive|derivation|integral|derivative|limit of|"
                           r"eigen\w+|matrix|determinant|polynomial|prime|factorial|modulo|probability|expected value|"
                           r"combinatorics|permutations?|combinations?|algebra|geometry|calculus|equations?|inequality|"
                           r"sum of|series converges?)\b", 3.0),
        _sig("arithmetic", r"\d[\d,.]*\s*(?:[+\-*/^x×÷=]|plus|minus|times|divided by)\s*\d[\d,.]*|\bsquare root\b|\b\d+\s*%\s*of\b", 3.0),
        _sig("logic_puzzle", r"\b(?:puzzle|riddle|brain ?teaser|paradox|syllogism|logic(?:al)?|deduce|deduction|infer|"
                             r"if (?:all|some|no) .{1,60}?(?:then|are|is)|knights and knaves|liar|always (?:lies|tells the truth)|"
                             r"truth[- ]teller|thought experiment)\b", 3.0),
        _sig("named_problem", r"\b(?:monty hall|trolley problem|missing dollar|prisoner'?s dilemma|birthday problem|tower of hanoi|"
                              r"river crossing|two envelopes?|sleeping beauty|fermi (?:estimate|problem)|pigeonhole|halting problem|"
                              r"traveling salesman|zeno)\b", 3.0),
        _sig("number_theory_stats", r"\b(?:gcd|lcm|greatest common (?:divisor|factor)|least common multiple|divisors?|divisible|remainders?|"
                                    r"factori[sz]e|factors? of|fractions?|decimals?|percent(?:age)?|ratios?|averages?|(?:the|arithmetic|geometric|sample|population) mean|mean of|median|mode of|"
                                    r"variance|standard deviation|sequence|series|exponents?|logarithms?|sqrt|odds|chance of|chances? that|"
                                    r"repeating|recurring|rational|irrational|integers?|parity|even numbers?|odd numbers?|binomial|"
                                    r"dimensions of|toggles?)\b", 3.0),
        _sig("deduction_words", r"\b(?:conclude|conclusion|follows? (?:from|that)|implies|therefore|premises?|suppose|assume that|"
                                r"hypothesis|axiom|necessarily|valid argument|sound argument|convince me|show that|demonstrate that|"
                                r"does the math add up|add up|equal(?:s)? to|is it equal|are they equal|which is (?:bigger|larger|smaller|greater))\b", 2.5),
        _sig("quantity_puzzle_money", r"\$\s?\d[\d.,]*[^.?!]{0,100}(?:\$\s?\d|\b(?:each|total|together|split|cost|costs|bill|change)\b)", 2.5),
        _sig("numeric_density", r"\d[\d.,]*\b[^\d\n]{0,40}\d[\d.,]*\b[^\d\n]{0,40}\d[\d.,]*", 2.0),
        _sig("geometry", r"\b(?:triangle|rectangle|circle|square|polygon|radius|diameter|perimeter|circumference|hypotenuse|"
                         r"angles?|area of|volume of|sides? \d)\b", 3.0),
        _sig("truth_evaluation", r"\b(?:true or false|is the statement|this sentence is false|is (?:the|this) (?:claim|argument|statement) "
                                 r"(?:true|valid|sound|false))\b", 2.5),
        _sig("ordering_puzzle", r"\b(?:older|younger|taller|shorter|heavier|lighter|faster|slower|richer|poorer|bigger|smaller)\b[^.?!]{0,50}"
                                r"\bthan\b.{0,80}\b(?:older|younger|taller|shorter|heavier|lighter|faster|slower|richer|poorer|bigger|smaller)\b"
                                r"[^.?!]{0,50}\bthan\b|\bwho is the (?:oldest|youngest|tallest|shortest|heaviest|lightest|fastest|slowest)\b", 3.0),
        _sig("numeric_rate_problem", r"\b\d+\b.{0,80}\bhow (?:long|much|far|fast|many)\b|\bhow (?:long|much|far|fast|many)\b.{0,80}\b\d+\b", 2.5),
        _sig("counting_extremes", r"\b(?:how many (?:ways|different|distinct|possible)|(?:minimum|maximum|smallest|largest|least|greatest) "
                                  r"(?:number|value|possible)|in how many)\b", 2.5),
        _sig("solve_calc", r"\b(?:solve|calculate|compute|work out|figure out how many|how many .{1,60}\?|"
                           r"what is the (?:value|result|answer|sum|product|area|volume|remainder))\b", 2.0),
        _sig("reasoning_ask", r"\b(?:reason (?:through|about)|think (?:step by step|through)|step by step|"
                              r"is (?:it|this) (?:true|valid|possible|correct) (?:that|to)|why (?:does|is|do|would|can't|cannot)|"
                              r"does it follow|logically|justify (?:your|the) answer|explain your reasoning|counterexample)\b", 2.0),
        _sig("quantity_word_problem", r"\b(?:train|trains|km/h|mph|per hour|apples|marbles|coins|dice|cards drawn|"
                                      r"age(?:s)? of|twice as|half as|each of the|remaining)\b", 1.5),
    ),
    TaskCategory.WRITING: (
        _sig("document_noun", r"\b(?:email|e-?mail|cover letter|resume|cv|essay|blog ?post|article|newsletter|press release|"
                              r"short story|story|poem|haiku|sonnet|lyrics|speech|toast|eulogy|tagline|slogan|caption|"
                              r"product description|bio|testimonial|thank[- ]you note|invitation|memo|script for|"
                              r"social media post|tweet|linkedin post|headline|abstract|paragraph|chapter|screenplay|monologue)\b", 3.0),
        _sig("writing_verb", r"\b(?:draft|compose|rewrite|rephrase|reword|paraphrase|proofread|copy-?edit|polish|"
                             r"edit (?:my|this|the)|revise|shorten|expand (?:on )?(?:this|my|the)|summari[sz]e|"
                             r"make (?:it|this) (?:sound|more|less)|tighten|punch up)\b", 2.5),
        _sig("style_ask", r"\b(?:tone|voice|formal|informal|casual|professional|friendly|persuasive|witty|humorous|warm|heartfelt|"
                          r"sympathetic|apologetic|funny|short|brief|concise|engaging|catchy|word count|\d+ words|under \d+ words|grammar|"
                          r"spelling|wording|phrasing|sound(?:s)? more)\b", 1.5),
        _sig("write_verb", r"\bwrite (?:me |us )?(?:a|an|the|my|some)\b", 1.0),
        _sig("craft_verbs", r"\b(?:craft|pen|author|ghost-?write|word|phrase|reword|smooth out|spruce up|jazz up|clean up|"
                            r"make (?:this|it|that) (?:sentence|paragraph|text|message|reply|memo|note|line)|"
                            r"less awkward|more natural|read better|flow better|sound better)\b", 2.5),
        _sig("short_forms", r"\b(?:limerick|announcement|blurb|opening line|tagline|jingle|riddle for kids|rap|ballad|ode|elegy|couplet|"
                            r"obituary|greeting|apology (?:text|message|note)|reply to|response to (?:a |the )?(?:customer|client|review|complaint)|"
                            r"statement|introduction|conclusion paragraph|personal statement|artist statement|about me|byline)\b", 2.5),
    ),
    TaskCategory.COMPUTER_USE: (
        _sig("pointer_action", r"\b(?:click|double[- ]click|right[- ]click|drag(?: and drop)?|hover (?:over|on)|scroll (?:up|down|to|through|until)|"
                               r"tap on|tick (?:it|the box|the checkbox)|untick|toggle (?:the |it |dark mode )?(?:on|off)?|"
                               r"select the (?:button|menu|tab|icon|checkbox|option)|check the (?:box|checkbox))\b", 4.0),
        _sig("ui_widgets", r"\b(?:checkbox|radio button|drop-?down|slider|toggle|text ?box|search ?box|address bar|search bar|scroll ?bar|"
                           r"three dots|hamburger menu|sidebar|toolbar|ribbon|tab bar|clipboard)\b", 2.5),
        _sig("keyboard_action", r"\b(?:type (?:in|into|the|out)|press (?:the )?(?:enter|escape|tab|ctrl|alt|shift|key|f\d+)|"
                                r"hit (?:enter|escape|the)|keyboard shortcut|hotkey|copy and paste|paste (?:it|this) (?:into|in))\b", 3.5),
        _sig("open_app", r"\b(?:open|launch|start|run|close|quit|minimi[sz]e|maximi[sz]e|switch to|alt-tab to|bring up) "
                         r"(?:the |my |a |an )?(?:\w+ ){0,2}(?:app|application|browser|window|tab|program|settings|control panel|"
                         r"file explorer|explorer|finder|terminal|notepad|chrome|firefox|edge|safari|excel|word|outlook|"
                         r"spotify|steam|discord|slack|vlc|calculator|task manager|desktop|folder|menu)\b", 4.0),
        _sig("use_the_computer", r"\b(?:use|using) (?:the |my |your )?(?:browser|mouse|keyboard|computer|desktop|screen|gui|app|"
                                 r"chrome|firefox|file explorer)\b|\bwhich (?:button|key|icon|menu) (?:you|i|did you) (?:pressed|clicked|used)\b", 3.5),
        _sig("screen_ui", r"\b(?:screenshot|screen ?shot|on (?:my|the) screen|desktop|taskbar|start menu|system tray|"
                          r"cursor|mouse|dialog box|pop-?up|the gui|user interface|ui element|button labell?ed|"
                          r"title bar|notification|wallpaper|monitor)\b", 2.5),
        _sig("web_navigation", r"\b(?:navigate to|go to (?:the )?(?:website|site|page|url|https?)|visit (?:the )?(?:website|site|page)|"
                               r"log ?in(?:to)?|sign ?in(?:to)?|sign up (?:on|for)|fill (?:in|out) (?:the |this )?(?:form|fields?)|"
                               r"submit the form|download the|upload the|bookmark|refresh the page|new tab)\b", 3.0),
        _sig("url", r"https?://\S+|\bwww\.\S+", 1.5),
        _sig("os_action", r"\b(?:install (?:the |a )?\w+ (?:app|software|program)|uninstall|take a screenshot|"
                          r"change (?:the |my )?(?:wallpaper|volume|brightness|resolution|wifi)|turn (?:on|off) (?:the )?(?:wifi|bluetooth)|"
                          r"rename (?:the )?(?:file|folder)|move (?:the )?(?:file|folder)|delete (?:the )?(?:file|folder)|empty the recycle bin)\b", 3.0),
    ),
}


@dataclass(frozen=True)
class Classification:
    category: Optional[TaskCategory]            # None when there is no evidence at all
    confidence: float                           # winner share of total evidence, 0..1 (0 when category is None)
    margin: float                               # winner score - runner-up score
    ambiguous: bool                             # margin < AMBIGUITY_MARGIN
    scores: dict = field(default_factory=dict)  # category value -> score (all six, fixed order)
    signals: dict = field(default_factory=dict) # category value -> tuple of matched signal names
    secondary: Optional[TaskCategory] = None    # runner-up when it has evidence

    def to_dict(self) -> dict:
        return {"category": self.category.value if self.category else None, "confidence": round(self.confidence, 4),
                "margin": round(self.margin, 4), "ambiguous": self.ambiguous, "scores": dict(self.scores),
                "signals": {k: list(v) for k, v in self.signals.items()},
                "secondary": self.secondary.value if self.secondary else None}


def normalize(text: str) -> str:
    """NFKC, unify quotes/dashes/whitespace; keeps case-insensitive matching and structure (newlines/fences) intact."""
    t = unicodedata.normalize("NFKC", text)
    t = t.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    t = t.replace("–", "-").replace("—", "-")
    return re.sub(r"[ \t\r\f\v]+", " ", t).strip()


def score_prompt(text: str) -> tuple[dict, dict]:
    """(scores, matched signal names) for every category, in canonical category order."""
    scores = {c.value: 0.0 for c in TaskCategory}
    matched = {c.value: [] for c in TaskCategory}
    for cat in TaskCategory:
        for sig in LEXICON[cat]:
            if sig.pattern.search(text):
                scores[cat.value] += sig.weight * MAX_HITS_PER_SIGNAL
                matched[cat.value].append(sig.name)
    return scores, {k: tuple(v) for k, v in matched.items()}


def classify(prompt: str, *, default: Optional[TaskCategory] = None) -> Classification:
    """Classify one prompt. ``default`` is returned as the category only when there is no evidence at all."""
    if not isinstance(prompt, str):
        raise ApexError("INVALID_PROMPT", f"prompt must be a string, got {type(prompt).__name__}", recoverable=True)
    if len(prompt) > MAX_PROMPT_CHARS:
        raise ApexError("PROMPT_TOO_LONG", f"prompt is {len(prompt)} chars; the limit is {MAX_PROMPT_CHARS}", recoverable=True)
    if default is not None and not isinstance(default, TaskCategory):
        raise ApexError("INVALID_DEFAULT", "default must be a TaskCategory or None", recoverable=True)
    text = normalize(prompt)
    scores, matched = score_prompt(text)
    total = sum(scores.values())
    if total == 0.0:
        return Classification(default, 0.0, 0.0, True, scores, matched, None)
    order = sorted(PRIORITY, key=lambda c: (-scores[c.value], PRIORITY.index(c)))
    top, second = order[0], order[1]
    margin = scores[top.value] - scores[second.value]
    return Classification(
        category=top, confidence=scores[top.value] / total, margin=margin, ambiguous=margin < AMBIGUITY_MARGIN,
        scores=scores, signals=matched, secondary=second if scores[second.value] > 0 else None)


def classify_many(prompts: Iterable[str], *, default: Optional[TaskCategory] = None) -> list[Classification]:
    return [classify(p, default=default) for p in prompts]


def classify_messages(messages: Sequence[ChatMessage], *, default: Optional[TaskCategory] = None) -> Classification:
    """Classify a conversation by its most recent user message."""
    for m in reversed(list(messages)):
        if getattr(m, "role", None) == "user":
            return classify(m.content, default=default)
    raise ApexError("NO_USER_MESSAGE", "conversation has no user message to classify", recoverable=True)
