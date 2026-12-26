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
            return ai_msg.text        # done
        # run every requested tool, append one ToolMessage per call
        for call in ai_msg.tool_calls:
            if call["name"] not in tools_by_name:
                tool_res = ToolMessage(
                    content=f"Unknown tool: {call['name']}", tool_call_id=call["id"]
                )
            else:
                try:
                    tool_res = tools_by_name[call["name"]].invoke(call)
                except Exception as exe:
                    print(f"Error in tool execution {exe}")
                    tool_res = ToolMessage(
                        content=str(exe),
                        tool_call_id=call["id"]
                    )
            messages.append(tool_res)
    return "Stopped: too many steps."
