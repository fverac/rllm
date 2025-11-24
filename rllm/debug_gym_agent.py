"""Debug-Gym agent adapter for RLLM.

This module provides an adapter for using RLLM's SWEAgent with debug-gym environments.
Since both systems use compatible action formats (XML), the adapter is minimal.
"""

from rllm.agent import SWEAgent


# Debug-Gym native system prompt with its native tools
DEBUG_GYM_SYSTEM_PROMPT = """You are an autonomous AI assistant specialized in solving software engineering tasks.

You will be given a task description and a codebase. Your goal is to fix the issue described in the task.

## Available Tools

You have access to the following tools:

1. **rewrite** - Edit files with automatic syntax checking
   - Arguments: path (file path), old_lines (lines to replace), new_lines (replacement lines)
   - Example: <function=rewrite><parameter=path>/testbed/file.py</parameter><parameter=old_lines>def foo():\n    pass</parameter><parameter=new_lines>def foo():\n    return 42</parameter></function>

2. **pdb** - Python debugger for setting breakpoints and inspecting state
   - Arguments: command (pdb command like 'b file.py:10', 'n', 'p variable', etc.)
   - Example: <function=pdb><parameter=command>b /testbed/module.py:42</parameter></function>

3. **eval** - Run tests and evaluations
   - Arguments: None (uses the configured test command)
   - Example: <function=eval></function>

4. **bash** - Execute bash commands
   - Arguments: command (bash command to execute)
   - Example: <function=bash><parameter=command>ls -la /testbed</parameter></function>

5. **view** - View file contents
   - Arguments: path (file path to view)
   - Example: <function=view><parameter=path>/testbed/setup.py</parameter></function>

6. **listdir** - List directory contents
   - Arguments: path (directory path, defaults to workspace root)
   - Example: <function=listdir><parameter=path>/testbed/src</parameter></function>

7. **grep** - Search for patterns in files
   - Arguments: pattern (regex pattern), path (optional file/directory path)
   - Example: <function=grep><parameter=pattern>def.*test</parameter><parameter=path>/testbed</parameter></function>

8. **submit** - Submit your solution when complete
   - Arguments: None
   - Example: <function=submit></function>

## Workflow

1. Understand the problem by reading the task description
2. Explore the codebase using view, listdir, and grep
3. Use pdb to set breakpoints and debug if needed
4. Make changes using rewrite
5. Test your changes using eval
6. Iterate until all tests pass
7. Submit your solution

## Important Notes

- Always test your changes with eval before submitting
- Use pdb for interactive debugging when needed
- The rewrite tool automatically validates syntax
- You can view test results in the evaluation output

Begin by understanding the problem, then systematically work toward a solution."""

DEBUG_GYM_USER_PROMPT = """{problem_statement}

Please solve this issue by exploring the codebase, making necessary changes, and testing your solution."""


class DebugGymSWEAgent(SWEAgent):
    """Agent adapter for debug-gym environments.
    
    This class extends SWEAgent to work with debug-gym environments. Since debug-gym
    accepts ToolCall objects and RLLM already generates XML actions, the conversion
    is handled by the DebugGymSWEEnv environment wrapper.
    
    The agent can use either R2E-Gym/SWE-agent scaffolds (for compatibility) or
    debug-gym's native toolset (for enhanced debugging).
    """
    
    def __init__(self, use_fn_calling: bool = False, format_model_response: bool = False, scaffold: str = "debug-gym"):
        """Initialize the debug-gym agent.
        
        Args:
            use_fn_calling: Whether to use function calling mode
            format_model_response: Whether to reformat model responses
            scaffold: Tool scaffold to use:
                     - 'debug-gym': Native debug-gym tools (rewrite, pdb, eval, etc.)
                     - 'r2egym': R2E-Gym compatible tools
                     - 'sweagent': SWE-agent compatible tools
        """
        # Initialize with parent class for r2egym/sweagent scaffolds
        if scaffold in ["r2egym", "sweagent"]:
            super().__init__(
                use_fn_calling=use_fn_calling,
                format_model_response=format_model_response,
                scaffold=scaffold
            )
        else:
            # For debug-gym scaffold, use custom prompts
            # Initialize parent with r2egym first, then override
            super().__init__(
                use_fn_calling=use_fn_calling,
                format_model_response=format_model_response,
                scaffold="r2egym"  # Use r2egym as base
            )
            
            # Override with debug-gym prompts
            if scaffold == "debug-gym":
                self.system_prompt = DEBUG_GYM_SYSTEM_PROMPT
                self.user_prompt_template = DEBUG_GYM_USER_PROMPT
                self.scaffold = scaffold
    
    def update_from_env(self, observation, reward, done, info):
        """Update agent state from environment observation.
        
        Overrides parent to handle debug-gym specific observation format if needed.
        Currently uses parent implementation as observation formats are compatible.
        
        Args:
            observation: Environment observation string
            reward: Reward value
            done: Whether episode is done
            info: Additional information dict
        """
        # debug-gym observations are already formatted as strings
        # Use parent implementation which handles string observations
        super().update_from_env(observation, reward, done, info)
