from rag.tools import divide_tool, multiply

print(divide_tool.invoke({"a": "abc", "b": 2}))