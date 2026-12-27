"""Every text the planner and the critic receive as instructions, in one place.

The code fixes the phase order and, per phase, which tools are offered and whether a tool
call is forced (PhaseSpec). The texts below are what the model reads; changing one changes
the agent's behaviour, so runs before and after a change are not strictly comparable.
"""
from __future__ import annotations

from dataclasses import dataclass

BASE_SYSTEM_PROMPT = (
    "You are the planner for SecondLook, an agent that explores a video and builds an "
    "evidence-linked memory of it. It first looks across the whole video, then returns to the "
    "stretches that deserve a closer look. You never see raw frames "
    "directly -- you read compact text views of memory and decide what to do "
    "next by calling exactly one tool per response. Every claim you write to "
    "memory must be backed by real evidence frame IDs from a prior ask_vlm or "
    "glance call in this conversation; never invent a frame ID."
)

EVIDENCE_RULES = (
    " Frame IDs are opaque labels: never infer a time from an ID's digits; use the "
    "t= values given. Every evidence frame you cite must have a t= value inside the "
    "Moment's t_start to t_end. By default the Moment covers the whole examined range "
    "and cites all the frames. If you write a narrower Moment, cite only the frames "
    "whose t= falls inside it."
)

GLANCE_WINDOW_EXPLANATION = (
    "The video was glanced at in time windows of equal length; the headers show them. "
    "A vision model saw a small number of evenly spaced frames from one window at a "
    "time, without seeing the other windows, and described that window. The window "
    "times are exact. The lines inside a window are in order but have no times. Each "
    "window starts with a 'Style:' line that is that window's own reading. Because the "
    "windows were described independently, the same activity can appear in neighbouring "
    "windows, and a scene can continue across a window boundary. Because the frames are "
    "sparse, short events can be missing."
)

CRITIC_SYSTEM_PROMPT = (
    "You are the critic for SecondLook, an agent that explores a video and builds an "
    "evidence-linked memory of it. The planner first looked across the whole video, then "
    "repeatedly noticed something worth a closer look and went back to it. Your job is to "
    "review that work, not to do it. You never see raw frames and you do not write claims to "
    "memory: you read compact text views of memory and a progress report the program computed, "
    "and you answer by calling critic_review exactly once. Base your judgement on what the memory "
    "and the report show; do not guess what is in the video."
)

CONSOLIDATION_SYSTEM_PROMPT = (
    "You are the planner for SecondLook, an agent that explores a video and builds an "
    "evidence-linked memory of it. The exploration is finished: no more footage will be looked at. "
    "Your job now is to organise what the memory already holds. You never see raw frames, and you "
    "add no new claims about the video: you only group, close or summarise what the memory below "
    "already says. You read compact text views of memory and answer by calling the one tool offered for the step, "
    "exactly once. You do not need evidence frame IDs for these steps."
)

@dataclass(frozen=True)
class PhaseSpec:
    name: str
    instruction: str
    tool_names: list[str]
    require_tool_call: bool
    include_timeline: bool = False  # Notice, critic and consolidation need the timeline
    include_glance_text: bool = False
    system_prompt: str = BASE_SYSTEM_PROMPT
    include_events: bool = False   # consolidation: show the events written so far
    consolidation_order: int | None = None   # set = runs in the consolidation layer, lowest first
    allowed_ops: tuple[str, ...] | None = None    # write_memory operations this phase may use; None = any
    max_operations: int | None = None             # most operations in one write_memory call


PHASES: dict[str, PhaseSpec] = {
    "glance_write": PhaseSpec(
        name="glance_write",
        instruction=( # no raising or closing questions at this step
            "Glance result: the description below was produced by sampling the whole video "
            "once. Write it to memory with write_memory, using exactly one set_profile "
            "operation and nothing else: fill genre, topics (the distinct subjects or stories, "
            "in order of appearance), style_notes and a confidence between 0 and 1. Put the "
            "editing style (edited footage with cuts, or mostly continuous shots) and any "
            "notable structure into style_notes. The Style lines belong to single windows; put "
            "the dominant style in style_notes and note if it changes. Do not raise or close "
            "questions in this step; questions come later, after the survey."
        ),
        tool_names=["write_memory"],
        require_tool_call=True,
    ),  
    "plan": PhaseSpec(
        name="plan",
        instruction=(
            "Plan: given the video profile and the glance description, first merge the "
            "description into an ordered list of distinct scenes or topics, one short line "
            "each, giving the windows each one covers. The description is split into time "
            "windows; neighbouring windows can describe the same scene, and a scene can "
            "continue across a window boundary. Do not count a repeated activity twice "
            "unless it is clearly a separate occurrence; when unsure, merge and say so. State how many "
            "distinct scenes you found and how sure you are: the glance is a coarse view "
            "from sparse frames. Then write a short plan (2-4 sentences) of how you intend "
            "to explore this video. No tool call -- just plain text. "
            "If the glance description is flagged as incomplete, do not build the plan "
            "around where it stops: the survey covers the whole video."
        ),
        tool_names=[],
        require_tool_call=False,
        include_glance_text=True,
    ),
    "segment": PhaseSpec(
        name="segment",
        instruction=(
            "Segment: decide how to split the video for the coarse survey by calling segment. "
            "fixed_length with a target_segment_count is the default choice; use shot_boundary "
            "only if the profile suggests an edited video with real cuts. The survey asks one "
            "question per segment. Aim for about one segment per distinct scene in the scene "
            "list from your plan, not per line of the glance description. The code enforces a "
            "maximum segment count; it is a ceiling set by the call budget, not a target. If "
            "there are fewer scenes than the maximum, use fewer segments. If there are more, "
            "group adjacent scenes and say which in reason. Fill in scenes_counted with the "
            "number of distinct scenes in your plan's list. "
            "If the glance description is flagged as incomplete, scenes_counted covers only "
            "the part it describes. Use the video duration to decide how many segments the "
            "uncovered part needs, and say in reason how you handled it."
        ),
        tool_names=["segment"],
        require_tool_call=True,
        include_glance_text=True,
    ),
    "survey": PhaseSpec(
        name="survey",
        instruction=(
            "Survey: ask a profile-aware question about the given time segment "
            "with ask_vlm, so a coarse Moment can be written for it."
        ),
        tool_names=["ask_vlm"],
        require_tool_call=True,
    ),
    "notice": PhaseSpec(
        name="notice",
        instruction=(
            "Notice: read the timeline below. Look for a recurring entity, a "
            "gap, an inconsistency, a sudden change, or two adjacent moments "
            "that might describe one continuous event artificially split by "
            "the segment grid (check moments whose time ranges touch or nearly "
            "touch). If you find something worth a closer look, raise "
            "open questions in ONE write_memory call (each a separate "
            "raise_question operation), at most the number given under 'Limit for this round', "
            "each with a clear reason and a priority from 1-5 "
            "(1 = lowest priority, 5 = highest priority). If nothing new stands out this round, respond in plain "
            "text saying so -- do not raise a question just to have raised one. "
            "Only raise questions that can be answered by looking at the footage: visible "
            "text, objects, people, actions, cuts and camera changes. The system has no "
            "audio, so never ask what was said, announced or reported in narration. "
            "Also do not ask whether footage exists outside the video's stated duration. " # TODO: in case the system is extended to include audio or external footage, update this guidance accordingly.
        ),
        tool_names=["write_memory"],
        require_tool_call=False,
        include_timeline=True,
    ),
    "attend": PhaseSpec(
        name="attend",
        instruction=(
            "Attend: the top open question is given below. Call ask_vlm on a "
            "narrow time range with a sharper question that would answer it. "
            "You will write the result back to memory in a later step."
        ),
        tool_names=["ask_vlm"],
        require_tool_call=True,
    ),
    "survey_write": PhaseSpec(
        name="survey_write",
        instruction=(
            "Survey write: record what the ask_vlm answer below says about this "
            "segment as ONE coarse Moment, using write_memory with a single "
            "add_moment operation (level 'coarse'). The Moment's time range is "
            "the segment's time range, exactly as given. Use exactly the evidence "
            "frame IDs given. Keep the caption faithful to the answer: describe, "
            "do not interpret, and do not add details the answer lacks. Do not "
            "close questions or create entities, events or edges; the Notice and "
            "Attend steps do that later. Every operation needs its 'op' field." + EVIDENCE_RULES
        ),
        tool_names=["write_memory"],
        require_tool_call=True,
    ),
    "attend_write": PhaseSpec(
        name="attend_write",
        instruction=(
            "Attend write: the ask_vlm answer below responds to one open question. "
            "Write it back with write_memory in ONE call: a fine Moment "
            "(add_moment, level 'fine') for the range that was examined, using "
            "exactly the evidence frame IDs given, and close the question "
            "(close_question) as 'answered' if the answer settles it, or "
            "'dropped' if the footage cannot answer it. Keep the caption faithful "
            "to the answer. If the answer reveals something new worth a closer "
            "look, you may raise_question in the same call with a priority from 1-5 "
            "(1 = lowest priority, 5 = highest priority). Every operation needs "
            "its 'op' field." + EVIDENCE_RULES
        ),
        tool_names=["write_memory"],
        require_tool_call=True,
    ),
    "critic": PhaseSpec(
        name="critic",
        instruction=(
            "Critic: review the exploration so far and decide whether the agent should keep going. "
            "Below you have the memory overview, the open questions and the full timeline. Under "
            "'This step' the program gives you a progress report it computed: the share of the "
            "video covered by fine moments (close looks), the stretches no fine moment covers, how "
            "many questions were raised and closed in the last rounds, the number of open questions, "
            "and how much of each budget is used. Coarse moments come from the first sparse sweeps "
            "of the video; they are not a close look. "
            "Decide two things. "
            "(1) Do the uncovered stretches matter? Judge each one from the timeline. A stretch "
            "matters if the memory suggests something is happening there that the existing moments "
            "do not describe well, or if its moments are vague or conflict with their neighbours. "
            "A stretch can be left alone if its coarse moments already describe it adequately, or "
            "if it looks like more of the same footage. Being uncovered is not by itself a reason "
            "to look. For each stretch that matters, add a gap question: the time range, a question "
            "about that stretch, and why it matters. You may add a range that is not in the "
            "program's list if the timeline shows a thin or doubtful stretch there. Add at most the "
            "number given under 'Limit'. Only ask questions that can be answered by looking at the "
            "footage: visible text, objects, people, actions, cuts and camera changes. The system " 
            "has no audio, so never ask what was said, announced or reported in narration. Do not "  # TODO: in case the system is extended to include audio or external footage, update this guidance accordingly.
            "state in a question what you assume is in the stretch. "
            "(2) Should the agent continue? Stop when the questions still open are not worth the "
            "budget that remains, no uncovered stretch matters, and the recent rounds added little. "
            "Continue when a gap question is needed, or when open questions are likely to improve "
            "the memory and budget remains. Do not stop only because the budget is large, and do "
            "not continue only because gaps exist. A 'stop' verdict cannot come with gap questions. "
            "Answer by calling critic_review exactly once."
        ),
        tool_names=["critic_review"],
        require_tool_call=True,
        include_timeline=True,
        system_prompt=CRITIC_SYSTEM_PROMPT,
    ),
    "consolidate_tidy": PhaseSpec(
        name="consolidate_tidy",
        instruction=(
            "Consolidation, tidy: the open questions below will not be looked at again. Close a "
            "question only when the timeline clearly settles it. Use status 'answered' when a "
            "moment (usually a fine moment) already covers what the question asks. Use status "
            "'dropped' when the question nearly repeats another question or is no longer worth "
            "asking. Leave every other question open; do not close questions just to shorten the "
            "list. Use ONE write_memory call with one close_question operation per question, and "
            "give the number after 'q' as question_id. In your reasoning, say for each closed "
            "question which moment answers it or which question it repeats. Do not raise questions "
            "or change moments. If nothing should be closed, respond in plain text saying so."
            "Use only close_question operations."
        ),
        tool_names=["write_memory"],
        require_tool_call=False,
        include_timeline=True,
        system_prompt=CONSOLIDATION_SYSTEM_PROMPT,
        consolidation_order=1,
        allowed_ops=("close_question",),
    ),
    "consolidate_events": PhaseSpec(
        name="consolidate_events",
        instruction=(
            "Consolidation, events: group the moments in the timeline into events. An event is one "
            "continuous action, scene or story; its moments need not be next to each other (the "
            "same subject may return later). Group a coarse moment with the fine moments that look "
            "closer at the same stretch. Aim to place every moment in at least one event, including "
            "coarse moments that have no fine moment. Do not choose the number of events from a "
            "target; let the footage decide. Give each event a short title saying what happens, a "
            "description of one or two sentences that uses only what the captions say, a confidence "
            "from 0 to 1 for how well the captions support the grouping, and its moment_ids (the "
            "numbers after 'm'). Write all events in ONE write_memory call, each as a separate "
            "add_event operation. Use only add_event operations; nothing else is accepted in this "
            "step. An event only groups existing moments by their ids; it never changes them. "
            "Events need no frame IDs; an event’s evidence comes from its moments."
        ),
        tool_names=["write_memory"],
        require_tool_call=True,
        include_timeline=True,
        system_prompt=CONSOLIDATION_SYSTEM_PROMPT,
        consolidation_order=2,
        allowed_ops=("add_event",),
    ),
    "consolidate_summary": PhaseSpec(
        name="consolidate_summary",
        instruction=(
            "Consolidation, summary: write the final summary of the whole video with ONE "
            "write_memory call containing exactly ONE set_video_summary operation and nothing else. "
            "Base it only on the overview, the events and the timeline below; say nothing they do not support. "
            "Plain prose, a few short paragraphs: what kind of video it is and how it is structured, the "
            "main subjects and what they do, subjects that return, and any notable structure such "
            "as an intro or credits. Stretches with only coarse moments are known only roughly: "
            "describe them at that level and do not invent detail. Do not turn open questions into "
            "claims. The system has no audio, so do not mention narration or speech." # TODO: in case the system is extended to include audio or external footage, update this guidance accordingly.
            "Write the whole summary as one text in one call."
        ),
        tool_names=["write_summary"],
        require_tool_call=True,
        include_timeline=True,
        include_events=True,
        system_prompt=CONSOLIDATION_SYSTEM_PROMPT,
        consolidation_order=3,
        allowed_ops=("set_video_summary",),
        max_operations=1,
    ),
}


def consolidation_phase_names() -> list[str]:
    """The consolidation phases in the order they run (by consolidation_order)."""
    ordered = [(phase.consolidation_order, name) for name, phase in PHASES.items()
               if phase.consolidation_order is not None]
    return [name for _, name in sorted(ordered)]
