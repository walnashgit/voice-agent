from typing import Optional

from app.tools.base import BaseTool, ToolResult
from app.llm.base import ToolCall
from app.logging import get_logger

logger = get_logger("tools.router")


class ToolRouter:
    """Routes and executes tool calls from the LLM."""

    def __init__(self):
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> "ToolRouter":
        """Register a tool with the router.

        Args:
            tool: The tool instance to register

        Returns:
            Self for method chaining
        """
        self._tools[tool.name] = tool
        logger.info(f"Registered tool: {tool.name}")
        return self

    def get_tool(self, name: str) -> Optional[BaseTool]:
        """Get a tool by name.

        Args:
            name: The tool name

        Returns:
            The tool instance or None if not found
        """
        return self._tools.get(name)

    @property
    def available_tools(self) -> list[str]:
        """List of registered tool names."""
        return list(self._tools.keys())

    async def execute(self, tool_call: ToolCall) -> ToolResult:
        """Execute a tool call.

        Args:
            tool_call: The tool call from the LLM

        Returns:
            ToolResult from executing the tool
        """
        tool = self._tools.get(tool_call.name)

        if not tool:
            logger.warning(f"Unknown tool: {tool_call.name}")
            return ToolResult(
                success=False,
                message=f"Unknown tool: {tool_call.name}"
            )

        logger.info(f"Executing tool: {tool_call.name} with args: {tool_call.args}")

        try:
            result = await tool.execute(**tool_call.args)
            logger.info(f"Tool {tool_call.name} result: {result.success} - {result.message}")
            return result

        except Exception as e:
            logger.error(f"Tool execution error: {e}")
            return ToolResult(
                success=False,
                message=f"Tool execution failed: {str(e)}"
            )
