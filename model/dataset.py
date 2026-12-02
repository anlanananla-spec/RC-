"""Runtime extracted from the verified LI-M5 v2 snapshot. See provenance.json.
Historical search/scheduling entrypoints are excluded.
"""

import torch


from torch_geometric.data import HeteroData


NODE_TYPES = ("device", "pin", "net", "port")


STRUCTURE = (
    ("device", "has_pin", "pin"),
    ("pin", "belongs_to", "device"),
    ("pin", "connects", "net"),
    ("net", "connected_by", "pin"),
    ("port", "connects", "net"),
    ("net", "has_port", "port"),
)


CAP = ("net", "cap_candidate", "net")


PIN_RES = ("pin", "res_candidate", "pin")


PORT_RES = ("port", "res_candidate", "pin")


RESISTANCE_RELATIONS = (PIN_RES, PORT_RES)


CANDIDATES = (CAP, *RESISTANCE_RELATIONS)


RC_COLUMNS = ("mean", "population_variance", "max", "min")


NET_GEOMETRY_COLUMNS = (
    "metal_area", "terminal_access_hpwl", "via_count",
    "layer_fraction_LI", "layer_fraction_M1", "layer_fraction_M2", "layer_fraction_M3", "layer_fraction_M4", "layer_fraction_M5",
)


RC = {
    "Cg": (("net",), "ground_cap_y", "ground_cap_y_mask", RC_COLUMNS),
    "Cc": ((CAP,), "edge_label", "edge_label_mask", RC_COLUMNS),
    "Reff": (RESISTANCE_RELATIONS, "edge_label", "edge_label_mask", RC_COLUMNS),
}


GEOMETRY = {
    "net_geometry": (("net",), "geometry_y", "geometry_y_mask", NET_GEOMETRY_COLUMNS),
    "spacing": ((CAP,), "geometry_y", "geometry_y_mask", ("minimum_spacing",)),
}


NODE_GEOMETRY = {"net_geometry": GEOMETRY["net_geometry"]}


def read_targets(store, value_key, mask_key, rows, width):
    if value_key not in store:
        if rows:
            raise ValueError(f"Missing {value_key} for {rows} rows")
        return torch.empty((0, width), dtype=torch.float64), torch.empty((0, width), dtype=torch.bool)

    values = store[value_key]
    if not torch.is_tensor(values):
        raise ValueError(f"{value_key} must be a tensor")
    if width == 1 and values.shape == (rows,):
        values = values.unsqueeze(-1)
    if values.shape != (rows, width):
        raise ValueError(f"{value_key}: got {tuple(values.shape)}, expected {(rows, width)}")
    values = values.to(torch.float64)
    if mask_key not in store:
        return values, torch.isfinite(values)

    mask = store[mask_key]
    if not torch.is_tensor(mask):
        raise ValueError(f"{mask_key} must be a tensor")
    if mask.shape in ((rows,), (rows, 1)):
        mask = mask.reshape(rows, 1).expand_as(values)
    if mask.shape != values.shape:
        raise ValueError(f"{mask_key}: got {tuple(mask.shape)}, expected {(rows, width)} or {(rows,)}")
    if mask.dtype != torch.bool and not ((mask == 0) | (mask == 1)).all():
        raise ValueError(f"{mask_key} must contain only boolean or 0/1 values")
    return values, mask.bool() & torch.isfinite(values)


def task_targets(graph, spec):
    stores, value_key, mask_key, _ = spec
    if len(stores) == 1:
        return graph[stores[0]][value_key], graph[stores[0]][mask_key]
    values = torch.cat([graph[store][value_key] for store in stores], dim=0)
    mask = torch.cat([graph[store][mask_key] for store in stores], dim=0)
    return values, mask


def read_graph(path, targets=None):
    # PyG HeteroData is serialized with pickle. Load a user-owned dataset.
    source = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(source, HeteroData):
        raise ValueError("Expected a PyG HeteroData graph, with RC and geometry label stores.")
    graph = HeteroData()
    for node in NODE_TYPES:
        x = source[node].get("x") if node in source.node_types else None
        if not torch.is_tensor(x) or x.ndim != 2 or x.size(1) == 0:
            if node == "port" and node not in source.node_types:
                x = torch.empty((0, 3))
            else:
                raise ValueError(f"Expected two-dimensional {node}.x")
        x = x.float()
        if not torch.isfinite(x).all():
            raise ValueError(f"{node}.x contains non-finite features")
        graph[node].x = x

    for edge in STRUCTURE + CANDIDATES:
        source_count = graph[edge[0]].num_nodes
        target_count = graph[edge[2]].num_nodes
        if edge not in source.edge_types:
            # A relation can have no rows. Preserve its store for consistent PyG batching.
            if edge in STRUCTURE and source_count and target_count:
                raise ValueError(f"Missing structural relation {edge!r}")
            index = torch.empty((2, 0), dtype=torch.long)
        else:
            index = source[edge].get("edge_index")
        if not torch.is_tensor(index) or index.dtype != torch.long or index.ndim != 2 or index.size(0) != 2:
            raise ValueError(f"{edge!r}.edge_index must be a torch.long tensor of shape [2, E]")
        if index.numel() and (index.min() < 0 or index[0].max() >= source_count or index[1].max() >= target_count):
            raise ValueError(f"{edge!r}.edge_index contains out-of-range endpoints")
        graph[edge].edge_index = index

    specs = (*RC.values(), *GEOMETRY.values()) if targets is None else targets.values()
    for stores, value_key, mask_key, columns in specs:
        for store in stores:
            rows = graph[store].num_nodes if isinstance(store, str) else graph[store].edge_index.size(1)
            try:
                values, mask = read_targets(source[store], value_key, mask_key, rows, len(columns))
            except ValueError as exc:
                raise ValueError(f"{store!r}: {exc}") from exc
            graph[store][value_key] = values
            graph[store][mask_key] = mask
    return graph
