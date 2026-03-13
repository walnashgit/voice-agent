from typing import Callable, Awaitable

from app.tools.base import BaseTool, ToolResult
from app.logging import get_logger

logger = get_logger("tools.play_audio")


class PlayAudioTool(BaseTool):
    """Tool for playing audio tracks."""

    def __init__(self, send_callback: Callable[[str], Awaitable[None]]):
        """Initialize the play audio tool.

        Args:
            send_callback: Async function to send play_audio message to client
        """
        self._send_callback = send_callback

    @property
    def name(self) -> str:
        return "play_audio"

    @property
    def description(self) -> str:
        return "Play an audio track for the user"

    async def execute(self, track: str = "unknown", **kwargs) -> ToolResult:
        """Execute the play audio tool.

        Args:
            track: The name/identifier of the audio track to play

        Returns:
            ToolResult indicating success
        """
        try:
            logger.info(f"Playing audio track: {track}")

            # Send play_audio message to client via callback
            await self._send_callback(track)

            return ToolResult(
                success=True,
                message=f"Now playing: {track}",
                data={"track": track}
            )

        except Exception as e:
            logger.error(f"Error playing audio: {e}")
            return ToolResult(
                success=False,
                message=f"Failed to play audio: {str(e)}"
            )
