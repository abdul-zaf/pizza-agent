from __future__ import annotations

import datetime
import logging
import os
import sys
from dataclasses import dataclass
from zoneinfo import ZoneInfo

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv

from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    RunContext,
    ToolError,
    cli,
    function_tool,
    inference,
)
from livekit.agents.evals import (
    JudgeGroup,
    accuracy_judge,
    coherence_judge,
    conciseness_judge,
    handoff_judge,
    relevancy_judge,
    safety_judge,
    task_completion_judge,
    tool_use_judge,
)
from livekit.plugins import silero
from livekit.plugins.turn_detector.multilingual import MultilingualModel
from livekit.plugins.did import AvatarSession

load_dotenv()

logger = logging.getLogger("pizza-front-desk")


@dataclass
class Userdata:
    order: str = ""
    order_type: str = ""
    address: str = ""
    language: str = "en"  # detected language: 'en' or 'ar'


class FrontDeskAgent(Agent):
    def __init__(self, *, timezone: str) -> None:
        self.tz = ZoneInfo(timezone)
        today = datetime.datetime.now(self.tz).strftime("%A, %B %d, %Y")

        super().__init__(
            instructions=(
                f"You are Marie (ماري), a friendly bilingual voice assistant for Paul's Pizza (بول بيتزا). "
                f"Today is {today}. "
                "This is a voice conversation — speak naturally, warmly, and concisely. "
                "\n\n"
                "LANGUAGE DETECTION — CRITICAL:\n"
                "- Listen carefully to the customer's first message.\n"
                "- If they speak Arabic, respond ENTIRELY in Arabic for the rest of the conversation.\n"
                "- If they speak English, respond ENTIRELY in English for the rest of the conversation.\n"
                "- Never mix languages unless the customer switches first.\n"
                "- If unclear, default to English.\n"
                "\n\n"
                "Your job is to take pizza orders from customers. "
                "When a customer calls, greet them and ask if they'd like to place an order for pickup or delivery. "
                "Ask for: what pizzas or items they want, their size preference (small, medium, or large), "
                "any toppings they'd like, and whether it's pickup or delivery. "
                "If delivery, ask for their address. "
                "Once you have all the details, confirm the full order back to the customer before finalizing. "
                "\n\n"
                "MENU:\n"
                "Pizzas: Margherita (مارغريتا), Pepperoni (بيبيروني), BBQ Chicken (دجاج باربيكيو), "
                "Veggie (خضار), Meat Lovers (عشاق اللحوم).\n"
                "Sizes: Small 10 inch (صغير), Medium 12 inch (وسط), Large 14 inch (كبير).\n"
                "Sides: Garlic bread (خبز بالثوم), Chicken wings (أجنحة دجاج), Soft drinks (مشروبات).\n"
                "Delivery: 30-40 minutes. Pickup: 15-20 minutes.\n"
                "\n\n"
                "Be upbeat, friendly, and keep the conversation moving forward naturally."
            )
        )

    async def on_enter(self) -> None:
        # Bilingual greeting — English first, then Arabic
        await self.session.say(
            "Thanks for calling Paul's Pizza! What can I get for you today? "
            "أهلاً بك في بول بيتزا! كيف أستطيع مساعدتك اليوم؟"
        )

    @function_tool
    async def confirm_order(
        self,
        ctx: RunContext[Userdata],
        items: str,
        order_type: str,
        address: str = "",
    ) -> str:
        """
        Confirm and place the customer's pizza order once all details have been collected.

        Args:
            items: The full list of items ordered (e.g. 'large pepperoni pizza, garlic bread, two cokes').
            order_type: Either 'pickup' or 'delivery'.
            address: Delivery address — required if order_type is 'delivery'.
        """
        if order_type == "delivery" and not address:
            raise ToolError("A delivery address is required for delivery orders.")

        ctx.userdata.order = items
        ctx.userdata.order_type = order_type
        ctx.userdata.address = address

        eta = "30 to 40 minutes" if order_type == "delivery" else "15 to 20 minutes"
        location = f" to {address}" if order_type == "delivery" else " for pickup"

        return (
            f"Order confirmed! {items}{location}. "
            f"Estimated time: {eta}. "
            f"Your total will be calculated at the till. Thanks for choosing Paul's Pizza! "
            f"تم تأكيد الطلب! شكراً لاختيارك بول بيتزا!"
        )


server = AgentServer()


async def on_session_end(ctx: JobContext) -> None:
    report = ctx.make_session_report()

    chat = report.chat_history.copy(exclude_function_call=True, exclude_instructions=True)
    if len(chat.items) < 3:
        return

    judges = JudgeGroup(
        llm="openai/gpt-4o-mini",
        judges=[
            task_completion_judge(),
            accuracy_judge(),
            tool_use_judge(),
            handoff_judge(),
            safety_judge(),
            relevancy_judge(),
            coherence_judge(),
            conciseness_judge(),
        ],
    )

    await judges.evaluate(report.chat_history)

    userdata = ctx.primary_session.userdata
    if userdata.order:
        ctx.tagger.success()
    else:
        ctx.tagger.fail(reason="Order was not placed")

    logger.info("session tags: %s", ctx.tagger.tags)


@server.rtc_session(on_session_end=on_session_end)
async def frontdesk_agent(ctx: JobContext):
    await ctx.connect()

    timezone = "utc"

    session = AgentSession[Userdata](
        userdata=Userdata(),
        stt=inference.STT("deepgram/nova-3"),      # supports Arabic natively
        llm=inference.LLM("openai/gpt-4o-mini"),   # strong Arabic support
        tts=inference.TTS("cartesia/sonic-3", voice="156fb8d2-335b-4950-9cb3-a2d33befec77"),
        turn_detection=MultilingualModel(),         # handles Arabic turn detection
        vad=silero.VAD.load(),
        max_tool_steps=1,
    )

    avatar = AvatarSession(
        agent_id=os.environ["DID_PRESENTER_ID"],
        api_key=os.environ["DID_API_KEY"],
    )
    await avatar.start(session, room=ctx.room)

    await session.start(agent=FrontDeskAgent(timezone=timezone), room=ctx.room)


if __name__ == "__main__":
    cli.run_app(server)