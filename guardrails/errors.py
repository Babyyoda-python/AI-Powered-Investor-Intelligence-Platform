"""Error guardrails: users get a safe message and an error ID; the details
(stack trace, Azure/DB messages) go only to the server log."""

import logging
import uuid

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from guardrails.inputs import InputRejected

logger = logging.getLogger("invint.errors")

GENERIC_MESSAGE = "Something went wrong while processing your request."


def register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(InputRejected)
    async def input_rejected(_: Request, exc: InputRejected) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_: Request, exc: RequestValidationError) -> JSONResponse:
        # One readable message instead of FastAPI's list of error objects.
        messages = []
        for error in exc.errors():
            message = str(error.get("msg", "Invalid request."))
            message = message.removeprefix("Value error, ")
            if error.get("type") == "missing":
                message = f"Missing field: {'.'.join(str(p) for p in error.get('loc', [])[1:])}"
            messages.append(message)
        return JSONResponse(status_code=400, content={"detail": " ".join(dict.fromkeys(messages)) or "Invalid request."})

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception) -> JSONResponse:
        error_id = uuid.uuid4().hex[:12]
        # The error ID goes on the request's trace, so the ID a user reports
        # finds the full trace in Application Insights.
        from observability.tracing import set_attributes
        set_attributes(**{"invint.error_id": error_id})
        logger.exception("Unhandled error %s on %s %s", error_id, request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={"detail": f"{GENERIC_MESSAGE} (error ID {error_id})", "error_id": error_id},
        )
