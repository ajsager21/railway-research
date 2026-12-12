
import networkx as nx
import pandas as pd


def greedy_portfolio(budget_b, projects_df):
    """Select corridors maximizing marginal metro population per dollar."""

    remaining = projects_df.copy()
    selected_ids = []
    connected_metros = set()
    remaining_budget = budget_b

    while True:
        affordable = remaining[
            remaining["total_cost_mid_b"] <= remaining_budget
        ].copy()

        if affordable.empty:
            break

        def marginal_population(row):
            marginal_pop = 0

            if row["metro_a"] not in connected_metros:
                marginal_pop += row["pop_a_m"]

            if row["metro_b"] not in connected_metros:
                marginal_pop += row["pop_b_m"]

            return marginal_pop

        affordable["marginal_population_m"] = affordable.apply(
            marginal_population, axis=1
        )

        affordable = affordable[
            affordable["marginal_population_m"] > 0
        ]

        if affordable.empty:
            break

        affordable["population_per_billion"] = (
            affordable["marginal_population_m"]
            / affordable["total_cost_mid_b"]
        )

        chosen = affordable.loc[
            affordable["population_per_billion"].idxmax()
        ]

        selected_ids.append(chosen["project_id"])
        connected_metros.add(chosen["metro_a"])
        connected_metros.add(chosen["metro_b"])

        remaining_budget -= chosen["total_cost_mid_b"]

        remaining = remaining[
            remaining["project_id"] != chosen["project_id"]
        ]

    selected = projects_df[
        projects_df["project_id"].isin(selected_ids)
    ].copy()

    return selected, connected_metros


def ridership_first_portfolio(budget_b, projects_df):
    """Select corridors maximizing modeled ridership potential per dollar."""

    remaining = projects_df.copy()
    selected_ids = []
    remaining_budget = budget_b

    while True:
        affordable = remaining[
            remaining["total_cost_mid_b"] <= remaining_budget
        ].copy()

        if affordable.empty:
            break

        affordable["ridership_per_billion"] = (
            affordable["ridership_potential_index"]
            / affordable["total_cost_mid_b"]
        )

        chosen = affordable.loc[
            affordable["ridership_per_billion"].idxmax()
        ]

        selected_ids.append(chosen["project_id"])
        remaining_budget -= chosen["total_cost_mid_b"]

        remaining = remaining[
            remaining["project_id"] != chosen["project_id"]
        ]

    selected = projects_df[
        projects_df["project_id"].isin(selected_ids)
    ].copy()

    return selected


def network_aware_portfolio_v2(
    budget_b,
    projects_df,
    new_metro_weight=1.0,
    network_extension_weight=1.0,
    network_connection_weight=2.0,
    ridership_weight=0.25
):
    """Select corridors balancing metro reach, network cohesion and ridership."""

    remaining = projects_df.copy()
    selected_ids = []
    G = nx.Graph()
    remaining_budget = budget_b

    max_ridership = projects_df["ridership_potential_index"].max()

    while True:
        affordable = remaining[
            remaining["total_cost_mid_b"] <= remaining_budget
        ].copy()

        if affordable.empty:
            break

        scores = []

        for _, row in affordable.iterrows():
            a = row["metro_a"]
            b = row["metro_b"]
            cost = row["total_cost_mid_b"]

            new_metros = int(a not in G) + int(b not in G)
            extends_network = (a in G) != (b in G)

            joins_components = (
                a in G and b in G and not nx.has_path(G, a, b)
            )

            ridership_score = (
                row["ridership_potential_index"] / max_ridership
                if max_ridership > 0 else 0
            )

            score = (
                new_metro_weight * new_metros
                + network_extension_weight * int(extends_network)
                + network_connection_weight * int(joins_components)
                + ridership_weight * ridership_score
            ) / cost

            scores.append(score)

        affordable["network_score"] = scores
        chosen = affordable.loc[affordable["network_score"].idxmax()]

        selected_ids.append(chosen["project_id"])
        G.add_edge(chosen["metro_a"], chosen["metro_b"])

        remaining_budget -= chosen["total_cost_mid_b"]
        remaining = remaining[
            remaining["project_id"] != chosen["project_id"]
        ]

    selected = projects_df[
        projects_df["project_id"].isin(selected_ids)
    ].copy()

    return selected, G


def run_strategy(budget_b, strategy, projects_df):
    """Run a named strategy and return a standardized portfolio DataFrame."""

    if strategy == "Population-first":
        selected, _ = greedy_portfolio(budget_b, projects_df)

    elif strategy == "Ridership-first":
        selected = ridership_first_portfolio(budget_b, projects_df)

    elif strategy == "Network-aware":
        selected, _ = network_aware_portfolio_v2(
            budget_b, projects_df, network_extension_weight=1
        )

    elif strategy == "Connectivity-first":
        selected, _ = network_aware_portfolio_v2(
            budget_b, projects_df, network_extension_weight=4
        )

    else:
        raise ValueError(f"Unknown investment strategy: {strategy}")

    return selected.copy()
