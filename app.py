import os
import logging
from uuid import uuid4
from typing import Any, Dict

from flask import Flask, jsonify, render_template, request
from dotenv import load_dotenv

from chat_chain import answer_question, ChatPipelineError

# Load local .env in development; on Render/production, env vars come from the platform.
load_dotenv()

app = Flask(__name__, static_folder="static", template_folder="templates")

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@app.route("/", methods=["GET"])
def index() -> Any:
    """
    Serve the main single-page UI.
    """
    return render_template("index.html")


@app.route("/api/chat", methods=["POST"])
def api_chat() -> Any:
    """
    Chat endpoint.

    Expects JSON body:
      {
        "message": "User question",
        "session_id": "optional-session-id"
      }

    Returns:
      {
        "reply": "Model response",
        "sources": [...],
        "session_id": "session-id-used"
      }
    """
    data: Dict[str, Any] = request.get_json(force=True, silent=True) or {}

    message = str(data.get("message", "")).strip()
    session_id = data.get("session_id")

    if not message:
        return jsonify({"error": "Missing 'message' in request body."}), 400

    if not os.getenv("GROQ_API_KEY"):
        return (
            jsonify(
                {
                    "error": (
                        "GROQ_API_KEY is not set. "
                        "Please configure it in your environment variables."
                    )
                }
            ),
            500,
        )

    if not session_id:
        session_id = str(uuid4())

    try:
        logger.info(
            "Received message for session %s: %s", session_id, message[:200]
        )

        result = answer_question(message, session_id=session_id)

        # Log the interpreted intent and sources for debugging only.
        logger.info(
            "Session %s intent=%s sources=%s",
            session_id,
            result.get("intent"),
            result.get("sources"),
        )

        return jsonify(
            {
                "reply": result["reply"],
                "sources": result.get("sources", []),
                "session_id": session_id,
            }
        )

    except ChatPipelineError as e:
        logger.exception("Chat pipeline error")
        return jsonify({"error": str(e)}), 500
    except Exception:
        # Log full stack trace internally, send a generic error to the user.
        logger.exception("Unexpected error in /api/chat")
        return (
            jsonify(
                {
                    "error": (
                        "Something went wrong while answering your question. "
                        "Please try again in a moment."
                    )
                }
            ),
            500,
        )


if __name__ == "__main__":
    # For local development: `python app.py`
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", 5000)), debug=True)
