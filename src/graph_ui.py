"""Plotly pipeline graph for the research workflow."""

import plotly.graph_objects as go


STAGES = (
    ("researcher", "Researcher", "Searches the web and reads pages"),
    ("analyst", "Analyst", "Interprets the evidence"),
    ("writer", "Writer", "Writes the report with sources"),
)

STAGE_ORDER = {stage_id: index for index, (stage_id, _, _) in enumerate(STAGES)}

COLOR_DONE = "#1f9d55"
COLOR_ACTIVE = "#8ab4f8"
COLOR_PENDING = "#3a3a3a"
COLOR_ARROW = "#6b6b6b"
COLOR_STOPPED = "#7a7a7a"
COLOR_TEXT = "#f4f4f4"
COLOR_SUBTEXT = "#a7a7a7"


def _stage_states(current_agent: str, progress: float, active: bool, cancelled: bool = False):
    """Return a status per stage: done, active, stopped, or pending."""
    if cancelled:
        return ["stopped"] * len(STAGES)
    if progress >= 1.0 or not active and progress >= 0.95:
        return ["done"] * len(STAGES)

    current_index = STAGE_ORDER.get(current_agent, -1)
    if current_index == -1:
        # Before the first stage starts, mark the first stage as active.
        states = ["pending"] * len(STAGES)
        states[0] = "active"
        return states

    states = []
    for index, _ in enumerate(STAGES):
        if index < current_index:
            states.append("done")
        elif index == current_index:
            states.append("active")
        else:
            states.append("pending")
    return states


def build_workflow_figure(
    current_agent: str = "",
    progress: float = 0.0,
    active: bool = True,
    cancelled: bool = False,
):
    """Build a horizontal pipeline graph of the three research stages."""
    states = _stage_states(current_agent, progress, active, cancelled)
    colors = {
        "done": COLOR_DONE,
        "active": COLOR_ACTIVE,
        "pending": COLOR_PENDING,
        "stopped": COLOR_STOPPED,
    }
    status_labels = {
        "done": "done",
        "active": "running",
        "pending": "waiting",
        "stopped": "stopped",
    }

    figure = go.Figure()

    # Connector lines between stages.
    for index in range(len(STAGES) - 1):
        figure.add_trace(
            go.Scatter(
                x=[index + 0.22, index + 0.78],
                y=[0, 0],
                mode="lines",
                line={"color": COLOR_ARROW, "width": 2},
                hoverinfo="skip",
                showlegend=False,
            )
        )

    for index, (_, title, subtitle) in enumerate(STAGES):
        state = states[index]
        figure.add_trace(
            go.Scatter(
                x=[index],
                y=[0],
                mode="markers+text",
                marker={
                    "size": 34,
                    "color": colors[state],
                    "line": {"color": "#ffffff" if state == "active" else "#555555", "width": 2},
                },
                text=[title],
                textposition="bottom center",
                textfont={"size": 14, "color": COLOR_TEXT},
                hovertext=f"{title}: {subtitle} ({status_labels[state]})",
                hoverinfo="text",
                showlegend=False,
            )
        )
        figure.add_annotation(
            x=index,
            y=0.28,
            text=subtitle,
            showarrow=False,
            font={"size": 11, "color": COLOR_SUBTEXT},
        )
        figure.add_annotation(
            x=index,
            y=-0.36,
            text=status_labels[state],
            showarrow=False,
            font={
                "size": 11,
                "color": colors[state] if state != "pending" else COLOR_SUBTEXT,
            },
        )

    figure.update_layout(
        height=230,
        margin={"l": 10, "r": 10, "t": 10, "b": 10},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis={
            "range": [-0.5, len(STAGES) - 0.5],
            "visible": False,
            "fixedrange": True,
        },
        yaxis={"range": [-0.6, 0.6], "visible": False, "fixedrange": True},
        showlegend=False,
        dragmode=False,
    )
    return figure


def render_workflow_graph(
    container,
    current_agent: str = "",
    progress: float = 0.0,
    active: bool = True,
    key: str = "workflow_graph",
    cancelled: bool = False,
):
    """Render the workflow graph inside a Streamlit container."""
    container.plotly_chart(
        build_workflow_figure(current_agent, progress, active, cancelled),
        use_container_width=True,
        config={"displayModeBar": False, "staticPlot": True},
        key=key,
    )
