"""Face recognition command handlers and tools."""

from __future__ import annotations

from typing import Any

from luna_core.brain.registry import ToolRegistry
from luna_core.context import AppContext
from luna_core.services.vision import strip_name_fillers


def _say(ctx: AppContext, text: str) -> None:
    if ctx.tts is not None:
        ctx.tts.speak(text)
    else:
        ctx.callbacks.append_message("luna", text)


def handle_who_am_i(ctx: AppContext) -> str:
    vision = ctx.vision
    if vision is None or not vision.ready:
        msg = (
            "Face recognition models are not available "
            "(check opencv-python is installed and models downloaded successfully)."
        )
        _say(ctx, msg)
        return msg
    _say(ctx, "Let me take a look at you.")
    frame = vision.get_shared_frame()
    if frame is None:
        msg = "I can't access the camera right now. Please make sure the webcam is connected."
        _say(ctx, msg)
        return msg
    identified = None
    encs = vision.get_face_embeddings(frame)
    if encs:
        identified = vision.identify_face(encs[0])
    if identified:
        msg = f"You are {identified}! Great to see you."
    else:
        msg = "I don't recognise you yet. Would you like to tell me your name so I can remember you?"
    _say(ctx, msg)
    return msg


def handle_learn_face(ctx: AppContext) -> None:
    vision = ctx.vision
    voice = ctx.voice
    if vision is None or not vision.ready:
        _say(
            ctx,
            "Face recognition models are not available "
            "(check opencv-python is installed and models downloaded successfully).",
        )
        return
    if voice is None:
        _say(ctx, "Voice input is unavailable right now.")
        return
    _say(ctx, "Sure! Please look at the camera. What is your name?")
    name_said = voice.listen(timeout=8, phrase_limit=5)
    if not name_said:
        _say(ctx, "I didn't hear a name. Please try again.")
        return
    name_said = strip_name_fillers(name_said)
    if not name_said:
        _say(ctx, "I couldn't make out a name. Please try again.")
        return
    frame = vision.get_shared_frame()
    if frame is None:
        _say(ctx, "I can't access the camera right now. Please make sure the webcam is connected.")
        return
    encs = vision.get_face_embeddings(frame)
    if encs:
        vision.register_face(name_said, encs[0])
        ctx.callbacks.append_message("system", f"👁 Face saved: {name_said}")
        _say(ctx, f"Done! I've saved your face as {name_said}. I'll recognise you next time.")
    else:
        _say(
            ctx,
            "I couldn't detect a face. Please make sure you're in front of the camera and well-lit.",
        )


def handle_forget_face(ctx: AppContext) -> None:
    vision = ctx.vision
    voice = ctx.voice
    if vision is None or voice is None:
        _say(ctx, "Face recognition or voice input is unavailable right now.")
        return
    _say(ctx, "Whose face should I forget? Please say the name.")
    name_said = voice.listen(timeout=8, phrase_limit=5)
    if not name_said:
        _say(ctx, "I didn't hear a name.")
        return
    cleaned = name_said.title().strip()
    if vision.forget_face(cleaned):
        ctx.callbacks.append_message("system", f"👁 Face removed: {cleaned}")
        _say(ctx, f"I've forgotten {cleaned}'s face.")
    else:
        _say(ctx, f"I don't have a face saved for {cleaned}.")


def register(registry: ToolRegistry, ctx: AppContext) -> None:
    @registry.tool(
        name="identify_current_user",
        description="Look through the webcam and identify the registered person in front of it.",
        parameters={"type": "object", "properties": {}},
    )
    def identify_current_user() -> dict[str, Any]:
        vision = ctx.vision
        if vision is None or not vision.ready:
            return {"identified": None, "error": "Face recognition models unavailable."}
        frame = vision.get_shared_frame()
        if frame is None:
            return {"identified": None, "error": "Camera frame unavailable."}
        encs = vision.get_face_embeddings(frame)
        if not encs:
            return {"identified": None, "message": "No face detected in frame."}
        name = vision.identify_face(encs[0])
        return {"identified": name}
