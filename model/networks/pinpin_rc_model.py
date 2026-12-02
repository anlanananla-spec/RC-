"""Runtime extracted from the verified LI-M5 v2 snapshot. See provenance.json.
Historical search/scheduling entrypoints are excluded.
"""

import torch


from torch.nn import functional as F


from dataset import PIN_RES, PORT_RES


from networks.mean_rc_model import MeanRCHead


from layer import symmetric_pair


def pinpin_graphs(graphs):
    """Clone caches; empty only the port-pin virtual prediction relation.

    Empty legacy stores retain schema compatibility for loaders/transforms, but
    no port-pin target contributes to scaling, loss, selection, or evaluation.
    Source graphs, port nodes and every structural edge remain untouched.
    """
    result = {}
    for case, graph in graphs.items():
        assert graph[PIN_RES].edge_label_mask[:, 0].any(), f'No valid pin-pin mean: {case}'
        clone = graph.clone()
        old = graph[PORT_RES]
        for key in list(clone[PORT_RES].keys()):
            del clone[PORT_RES][key]
        clone[PORT_RES].edge_index = old.edge_index[:, :0].clone()
        clone[PORT_RES].edge_label = old.edge_label[:0].clone()
        clone[PORT_RES].edge_label_mask = old.edge_label_mask[:0].clone()
        result[case] = clone
    return result


class PinPinRCHead(MeanRCHead):
    """A single Reff head; no trainable port context or port-pin output branch."""
    def __init__(self, arm='mean_only', transform=None, base=None):
        super().__init__('Reff', arm, transform, base)
        self.spec = ((PIN_RES,), *self.spec[1:])
        del self.base.port_context
        del self.base.port_norm

    def features(self, graph):
        net = graph['net'].topology_embedding
        update = self.base.geometry_gate(net, self.base.geometry_embedding(graph['net'].predicted_geometry))
        pin = graph['pin'].topology_embedding
        relation = graph[('net', 'connected_by', 'pin')].edge_index
        pin = self.base.pin_norm(pin + self.base.pin_context((update, pin), relation))
        left, right = graph[PIN_RES].edge_index
        return symmetric_pair(pin[left], pin[right])

    def log_prediction(self, graph):
        features = self.features(graph)
        if self.arm == 'mean_direct':
            relation = graph[('net', 'connected_by', 'pin')].edge_index
            left, right = graph[PIN_RES].edge_index
            source, destination = relation
            counts = torch.bincount(destination, minlength=graph['pin'].num_nodes)
            assert (counts <= 1).all() and (counts[left] == 1).all() and (counts[right] == 1).all()
            geometry = graph['net'].predicted_geometry
            parent = geometry.new_zeros((graph['pin'].num_nodes, 9))
            parent.index_add_(0, destination, geometry[source])
            features = torch.cat((features, symmetric_pair(parent[left], parent[right])), dim=1)
        return F.softplus(self.base.output_head(features).double())
