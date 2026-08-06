class APICreditExhaustedError(RuntimeError):
    def __init__(self, api_name: str, detail: str = ""):
        super().__init__(detail)
        self.api_name = api_name
        self.detail = detail


def is_deepseek_balance_exhausted_error(error: Exception) -> bool:
    message = str(error).lower()
    return "insufficient balance" in message or "balance is insufficient" in message


def messages_to_dict(messages):
    messages_dict = []
    for message in messages:
        if hasattr(message, 'model_dump'):
            msg_dict = message.model_dump()
            if 'reasoning_details' in msg_dict:
                del msg_dict['reasoning_details']
            messages_dict.append(msg_dict)
        elif isinstance(message, dict):
            messages_dict.append(message)
        else:
            msg_dict = {"role": getattr(message, "role", None)}
            if hasattr(message, "content"):
                msg_dict["content"] = message.content
            if hasattr(message, "tool_calls") and message.tool_calls:
                msg_dict["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": tc.type,
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments
                        }
                    } for tc in message.tool_calls
                ]
            if hasattr(message, "tool_call_id"):
                msg_dict["tool_call_id"] = message.tool_call_id
            if hasattr(message, "reasoning"):
                msg_dict["reasoning"] = message.reasoning
            if hasattr(message, "reasoning_details"):
                msg_dict["reasoning_details"] = message.reasoning_details
            messages_dict.append(msg_dict)
    return messages_dict
