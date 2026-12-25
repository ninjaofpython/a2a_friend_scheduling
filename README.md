# Pickleball scheduling with A2A agents

A local multi-agent demo that finds overlapping availability and schedules a pickleball court. A host agent discovers and talks to three friend agents using the Agent-to-Agent (A2A) protocol.

The host and Karley use Google ADK with the LiteLLM OpenAI adapter; Nate uses CrewAI; Kaitlynn uses LangGraph. All four use GPT-4o mini. A2A traffic stays on localhost, while model requests send relevant conversation and tool data to OpenAI.

## Project layout

| Directory | Role | Local port |
| --- | --- | --- |
| `host_agent_adk/` | ADK host, remote-agent connections and court tools | 8088 |
| `karley_agent_adk/` | Karley's ADK friend agent | 10002 |
| `nate_agent_crewai/` | Nate's CrewAI friend agent | 10003 |
| `kaitlynn_agent_langgraph/` | Kaitlynn's LangGraph friend agent | 10004 |

Each friend exposes an A2A agent card and generates a sample calendar at startup. The court schedule is in memory; this is a demo, not a real court reservation service.

## Requirements

Python 3.12, [uv](https://docs.astral.sh/uv/), and an OpenAI API key with available credit. Run the commands below from the project root. Set `OPENAI_API_KEY` in each terminal before starting an agent. Keep the key private; `.env` files and local runtime data are Git-ignored. An exported environment variable takes precedence over dotenv files.

## Start the agents

Open a separate terminal for each command. Start the three friends first, then the host so it can discover them.

```sh
uv run --locked --directory karley_agent_adk python .
uv run --locked --directory nate_agent_crewai python .
uv run --locked --directory kaitlynn_agent_langgraph python -m app
uv run --locked --directory host_agent_adk adk web --port 8088
```

Open the local address printed by ADK (normally http://127.0.0.1:8088/dev-ui/) and select `host`. If a friend starts after the host, restart the host to discover it. Stop each process with Ctrl+C in its terminal.

## Try a request

Ask: "Ask Karley, Nate and Kaitlynn for today's available times. List each reply separately. Do not book a court."

Check discovery at http://localhost:10002/.well-known/agent-card.json, and repeat for ports 10003 and 10004. In ADK's Events view, inspect each `send_message` call and response. The request flows from `host_agent_adk/host/agent.py` through `remote_agent_connection.py` to each friend's `agent_executor.py`.

Restarting a friend generates a new sample calendar. Model calls require the API key and may incur OpenAI usage charges.

## Inspiration

This project was inspired by [Agent2Agent (A2A) Crash Course: Full Walkthrough With Real Multi-Agent Examples](https://www.youtube.com/watch?v=mFkw3p5qSuA&t=2797s). This version replaces the Gemini endpoints with OpenAI endpoints.
