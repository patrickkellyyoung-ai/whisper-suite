import json

class AgentLoop:
    def __init__(self, agent, context):
        self.agent = agent
        self.context = context

    def run(self, initial_task: str):
        self.context.append(f"Task: {initial_task}")
        while True:
            reasoning = self.agent.reason(self.context[-1])
            self.context.append(f"Reasoning: {reasoning}")
            
            # Simple parsing for tool selection: "TOOL:name|ARGS:{...}"
            if "TOOL:" not in reasoning:
                break
            
            try:
                parts = reasoning.split("TOOL:")
                tool_info = parts[1].split("|")
                tool_name = tool_info[0].strip()
                args_str = tool_info[1].replace("ARGS:", "").strip()
                args = json.loads(args_str)
                
                observation = self.agent.execute_tool(tool_name, args)
                self.context.append(f"Observation: {observation}")
                
                if self.agent.is_task_complete(observation):
                    break
            except Exception as e:
                self.context.append(f"Error: {str(e)}")
                break
        return self.context

if __name__ == "__main__":
    class MockAgent:
        def __init__(self):
            self.context = []
        def reason(self, context):
            if "Task: hello" in context:
                return "Reasoning: I will say hi. TOOL:echo|ARGS:{\"text\": \"hi\"}"
            return "Task complete."
        def execute_tool(self, tool_name, args):
            if tool_name == "echo":
                return args["text"]
            return ""
        def is_task_complete(self, observation):
            return observation == "hi"

    agent = MockAgent()
    loop = AgentLoop(agent, agent.context)
    result = loop.run("hello")
    print("LOOP_OK")
