from langchain.messages import HumanMessage, ToolMessage, SystemMessage

def run_agent(question, model, tools, max_steps=5, system_prompt=None):
    tools_by_name = {t.name : t for t in tools}
    messages = []
    if system_prompt:
        messages.append(SystemMessage(content=system_prompt))
    messages.append(HumanMessage(content=question))
    for step in range(max_steps):
        ai_msg = model.invoke(messages)
        print(f"\nStep {step + 1}: tool calls = {ai_msg.tool_calls}")
        messages.append(ai_msg)
        if not ai_msg.tool_calls:
            return ai_msg.text
        direct_results = []
        for call in ai_msg.tool_calls:
            tool = tools_by_name.get(call["name"])
            if tool is None:
                tool_res = ToolMessage(
                    content=f"Unknown tool: {call['name']}", tool_call_id=call["id"]
                )
            else:
                try:
                    tool_res = tool.invoke(call)
                except Exception as exe:
                    print(f"Error in tool execution {exe}")
                    tool_res = ToolMessage(
                        content=str(exe),
                        tool_call_id=call["id"]
                    )
            messages.append(tool_res)
            direct_results.append(bool(tool and tool.return_direct))
        # only skip the model when EVERY call in this step is return_direct
        if all(direct_results):
            return "\n".join(m.content for m in messages[-len(direct_results):])
    return "Stopped: too many steps."
