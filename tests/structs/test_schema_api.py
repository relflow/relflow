import json
import pickle
import re

import pytest
from beartype.roar import BeartypeCallHintParamViolation

import relflow as rf
from relflow.architecture.graph import ModelGraph
from relflow.structs.enums import TensorKey


def test_schema_pickle_does_not_retain_selection_closures():
    model = rf.Model(id=rf.Category(predict=True), d_model=8, n_heads=2)
    wanted = {"id"}
    selected = model.select(rf.predicate(lambda node: node.name in wanted) & (rf.where("type") == "category"))
    roles = model.schema.roles

    restored = pickle.loads(pickle.dumps(model.schema))

    assert selected == [model.schema.requests["/id"]]
    assert restored.model_dump() == model.schema.model_dump()
    assert restored.roles == roles
    assert restored.select(rf.where("type") == "category") == [restored.requests["/id"]]


def test_model_constructor_supports_direct_binding_and_opt_in_queries():
    model = rf.Model(
        job_code=rf.Category(query='source["job code"]', description="Job code from OpenML"),
        amount=rf.Number(),
        label=rf.Category(predict=True, embed=False, topk=[2, 3]),
        d_model=32,
        mixer=rf.Transformer(n_layers=2),
        n_heads=4,
        batch_size=8,
    )
    params = model.schema

    assert model.batch_size == 8
    assert params.d_model == 32
    assert params.fields.name is None
    assert params.fields.length == 1
    assert params.fields.mixer.n_layers == 2
    assert params.fields.n_heads == 4

    job = params.requests["/job_code"]
    assert job.name == "job_code"
    assert job.description == "Job code from OpenML"
    assert job.query == ('source["job code"]',)
    assert "size" not in job.model_dump()

    amount = params.requests["/amount"]
    assert amount.query is None
    assert amount.active is True
    assert amount.embed is False

    label = params.requests["/label"]
    assert label.predict is True
    assert label.embed is False
    assert label.topk == [2, 3]
    assert params.objectives == ["/label"]
    assert params.reconstruct == []


def test_model_constructor_rejects_duplicate_sources():
    with pytest.raises(ValueError, match="duplicate field name"):
        rf.Model(amount=rf.Number(), fields={"amount": rf.Number()}, d_model=16, n_heads=4)


def test_model_constructor_accepts_branch_nodes_with_optional_leaf_queries():
    model = rf.Model(
        transactions=rf.Branch(
            amount=rf.Number(),
            merchant_code=rf.Category(query='source["merchant code"]', description="merchant code"),
            length=4,
        ),
        d_model=16,
        n_heads=4,
    )
    params = model.schema

    assert "/transactions" in params.branches

    amount = params.requests["/transactions/amount"]
    assert amount.query is None
    assert params.shapes["/transactions/amount"] == (1, 4)

    merchant = params.requests["/transactions/merchant_code"]
    assert merchant.name == "merchant_code"
    assert merchant.description == "merchant code"
    assert merchant.query == ('source["merchant code"]',)
    assert "capacity" not in merchant.model_dump()


def test_branch_reconstruct_accepts_rate_and_query():
    policy = rf.reconstruct(query="recent", rate=0.5)
    branch = rf.Branch(amount=rf.Number(), length=4, task=policy)
    model = rf.Model(transactions=branch, d_model=16, n_heads=4)

    bound = model.schema.branches["/transactions"]
    assert bound.task == policy


def test_branch_mask_validation_rejects_invalid_bound_configs():
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        rf.Schema.model_validate(
            {
                "d_model": 16,
                "fields": {
                    "type": "branch",
                    "length": 1,
                    "masks": [{"count": 1}],
                    "fields": [{"name": "amount", "type": "number"}],
                },
            }
        )

    with pytest.raises(TypeError, match="task expects a task"):
        rf.Model(
            transactions=rf.Branch(amount=rf.Number(), length=2, task={"offset": 2}),
            d_model=16,
            n_heads=4,
        )

    with pytest.raises((TypeError, ValueError), match="probability"):
        rf.Model(transactions=rf.Branch(amount=rf.Number(), length=2, hide=(True,)), d_model=16, n_heads=4)


def test_model_constructor_accepts_root_branch_options():
    model = rf.Model(
        amount=rf.Number(),
        d_model=16,
        mixer=None,
        n_heads=4,
        description="event records",
        embed=True,
        attention=False,
        reduction=rf.Attention(n_outputs=3, n_layers=2),
        dropout=0.2,
    )
    params = model.schema

    assert params.fields.name is None
    assert params.fields.description == "event records"
    assert params.fields.embed is True
    assert params.fields.attention is False
    assert params.fields.length == 1
    assert params.fields.reduction == rf.Attention(n_outputs=3, n_layers=2)
    assert params.fields.dropout == 0.2
    assert params.embed == ["/"]
    assert params.shapes["/amount"] == (1,)


def test_disabled_attention_round_trips_as_false() -> None:
    model = rf.Model(
        d_model=8,
        mixer=None,
        n_heads=2,
        attention=False,
        items=rf.Branch(length=2, attention=False, mixer=None, value=rf.Number),
    )
    schema = model.schema

    serialized = schema.model_dump_json(round_trip=True)
    payload = json.loads(serialized)

    assert payload["fields"]["attention"] is False
    assert payload["fields"]["fields"][0]["attention"] is False
    restored = rf.Schema.model_validate_json(serialized)
    assert restored.model_dump(mode="python") == schema.model_dump(mode="python")
    assert all(branch.attention is False for branch in restored.branches.values())


@pytest.mark.parametrize("nested", [False, True])
def test_schema_rejects_string_none_attention(nested: bool) -> None:
    schema = rf.Schema.from_tree(
        d_model=8,
        n_heads=2,
        items=rf.Branch(length=2, value=rf.Number),
    )
    payload = schema.model_dump(mode="python")
    branch = payload["fields"]["fields"][0] if nested else payload["fields"]
    branch["attention"] = "none"

    with pytest.raises(ValueError, match="attention"):
        rf.Schema.model_validate(payload)


@pytest.mark.parametrize("constructor", [rf.Model, rf.Schema.from_tree])
def test_tree_constructors_reject_children_that_are_not_definitions(constructor) -> None:
    with pytest.raises(TypeError, match="tree field 'unexpected'.*must be a Branch, Leaf, or Twig instance or class"):
        constructor(amount=rf.Number(), d_model=16, mixer=rf.Transformer(n_layers=1), n_heads=4, unexpected=2)


def test_schema_rejects_embedding_a_branch_without_active_output() -> None:
    with pytest.raises(ValueError, match="embed=True but no active descendant output"):
        rf.Model(
            empty=rf.Branch(embed=True, value=rf.Number(active=False)),
            target=rf.Number(predict=True),
            d_model=8,
            n_heads=2,
        )


def test_model_constructor_rejects_root_length_argument():
    with pytest.raises(TypeError, match="tree field 'length'"):
        rf.Model(amount=rf.Number(), d_model=16, mixer=rf.Transformer(n_layers=2), n_heads=4, length=3)


def test_model_constructor_accepts_root_pretraining():
    model = rf.Model(amount=rf.Number(), d_model=16, mixer=rf.Transformer(n_layers=2), n_heads=4, task=rf.reconstruct())

    assert model.schema.fields.task == rf.reconstruct()
    assert model.schema.reconstruct == ["/amount"]


def test_model_select_returns_nodes_and_update_refreshes_cached_role_views():
    model = rf.Model(preset="small", amount=rf.Number, label=rf.Category(predict=True, embed=False), d_model=16)
    params = model.schema

    numeric = rf.where("type") == "number"
    assert model.select(numeric) == model.select(rf.where("type") == "number")

    model.update(numeric, weight=2.0)
    assert params.requests["/amount"].weight == 2.0

    model.update(rf.where("name") == "amount", description="Transaction amount")
    assert model.select(rf.where("description") == "Transaction amount") == [params.requests["/amount"]]

    supervised = rf.where("predict")
    assert model.select(rf.where("reconstruct"), include_root=False) == []
    assert model.select(supervised, include_root=False) == [params.requests["/label"]]

    model.update(rf.where("name") == "amount", predict=True)
    assert params.requests["/amount"].predict is True
    assert model.select(supervised, include_root=False) == [
        params.requests["/amount"],
        params.requests["/label"],
    ]

    model.update(rf.where("name") == "amount", predict=False)
    assert params.requests["/amount"].predict is False
    assert model.select(supervised, include_root=False) == [params.requests["/label"]]


def test_schema_predicate_constructors_back_public_dsl():
    schema = rf.Schema.from_tree(amount=rf.Number, d_model=8, n_heads=2)

    def named_amount(node):
        return node.name == "amount"

    attribute = rf.NodeAttribute.named("name")
    for selector in (rf.predicate(named_amount), rf.NodePredicate(func=named_amount), attribute == "amount"):
        assert schema.select(selector) == [schema.requests["/amount"]]


def test_node_predicates_reject_undeclared_configuration():
    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        rf.NodePredicate(func=lambda node: True, unsupported=True)


@pytest.mark.parametrize("wrapped", [False, True])
def test_select_rechecks_callable_state_without_retaining_it_for_mutations(wrapped):
    model = rf.Model(preset="small", amount=rf.Number, memo=rf.Number, d_model=8)
    wanted = {"amount"}
    calls = 0

    def chosen(node):
        nonlocal calls
        calls += 1
        return node.name in wanted

    selector = rf.predicate(chosen) if wrapped else chosen
    assert model.select(selector) == [model.schema.requests["/amount"]]
    wanted.clear()
    wanted.add("memo")
    assert model.select(selector) == [model.schema.requests["/memo"]]
    count = calls
    model.update(rf.where("name") == "amount", description="Transaction amount")
    assert calls == count


def test_where_predicates_use_current_field_and_comparison_values():
    model = rf.Model(preset="small", amount=rf.Number, label=rf.Category(topk=[2]), d_model=8)
    unnamed = rf.where("description").is_null()
    assert model.select(unnamed, include_root=False) == list(model.schema.requests.values())
    model.schema.requests["/amount"].description = "Transaction amount"
    assert model.select(unnamed, include_root=False) == [model.schema.requests["/label"]]

    expected = [2]
    selector = rf.where("topk") == expected
    assert model.select(selector) == [model.schema.requests["/label"]]
    expected.append(3)
    assert model.select(selector) == []

    assert model.select(rf.where("name").matches(re.compile("AMOUNT", re.IGNORECASE))) == [
        model.schema.requests["/amount"]
    ]
    assert model.select(rf.where("name").matches(re.compile("AMOUNT"))) == []


def test_fixed_roles_reuse_an_immutable_projection_without_exposing_mutable_lists():
    model = rf.Model(
        preset="small",
        items=rf.Branch(length=2, value=rf.Number(task=rf.reconstruct(rate=0.5))),
        label=rf.Boolean(predict=True),
        embed=True,
        d_model=8,
    )
    schema = model.schema
    projection = schema.roles
    expected = {
        "reconstruct": ["/items/value"],
        "objectives": ["/items/value", "/label"],
        "decodes": ["/label"],
        "embed": ["/"],
    }
    for name, values in expected.items():
        returned = getattr(schema, name)
        assert returned == values
        returned.clear()
        assert getattr(schema, name) == values
        assert schema.roles is projection

    selected = rf.where("address") == "/items"
    model.update(selected, task=rf.reconstruct(), embed=True)
    changed = schema.roles
    assert changed is not projection
    assert schema.decodes == ["/items/value", "/label"]
    assert schema.embed == ["/", "/items"]

    with model.override(selected, task=None, embed=False):
        assert schema.roles is not changed
        assert schema.decodes == ["/label"]
        assert schema.embed == ["/"]
    assert schema.roles == changed

    model.extend(rf.where("address") == "/", extra=rf.Number(embed=True))
    assert schema.embed == ["/", "/items", "/extra"]
    model.delete(rf.where("name") == "extra")
    assert schema.roles == changed


def test_reconstruction_queries_keep_tree_order_and_refresh_after_edits_and_rollback():
    schema = rf.Schema.from_tree(
        d_model=8,
        n_heads=2,
        history=rf.Branch(
            length=4,
            task=rf.reconstruct(ignore="answer"),
            z=rf.Number,
            answer=rf.Number(predict=True),
            a=rf.Number(task=rf.reconstruct(rate=0.5)),
        ),
        unused=rf.Number(active=False, task=rf.reconstruct()),
    )
    history = rf.where("address") == "/history"
    target = rf.where("reconstruct")
    active_target = target & rf.where("active")

    def check(*addresses):
        expected = [schema.requests[address] for address in addresses]
        assert schema.reconstruct == list(addresses)
        assert schema.select(target) == expected
        assert schema.select(active_target, include_root=False) == expected

    check("/history/z", "/history/a")
    schema.select(target).clear()
    with schema.override(history, task=None):
        check("/history/a")
        with pytest.raises(ValueError, match="task conflict"):
            schema.update(rf.where("name") == "a", predict=True)
        check("/history/a")
    check("/history/z", "/history/a")
    schema.extend(history, new=rf.Number)
    check("/history/z", "/history/a", "/history/new")
    schema.delete(rf.where("name") == "z")
    check("/history/a", "/history/new")
    schema.update(rf.where("name") == "unused", active=True)
    check("/history/a", "/history/new", "/unused")


@pytest.mark.parametrize("failure", ["validation", "rebuild"])
def test_failed_mutation_restores_fixed_roles_and_runtime_graph(monkeypatch, failure):
    model = rf.Model(preset="small", amount=rf.Number, label=rf.Boolean(predict=True), d_model=8)
    roles = model.schema.roles
    nodes = model.nodes

    def fail(module):
        raise RuntimeError("rebuild failed")

    if failure == "rebuild":
        monkeypatch.setattr(ModelGraph, "rebuild", fail)
    options = {"n_heads": 3} if failure == "validation" else {}
    error = ValueError if failure == "validation" else RuntimeError
    message = "n_heads" if failure == "validation" else "rebuild failed"
    with pytest.raises(error, match=message):
        model.update(rf.where("name") == "amount", predict=True, embed=True, **options)

    assert model.schema.roles == roles
    assert model.schema.forward_for("train") == ["/label"]
    assert model.schema.forward_for("predict") == ["/label"]
    assert model.nodes is nodes


def test_bare_where_and_its_negation_are_complements_or_reject_non_boolean_attributes():
    model = rf.Model(preset="small", amount=rf.Number, label=rf.Number(predict=True), d_model=16)
    params = model.schema
    nodes = params.select(lambda node: True, include_root=False)

    predicted = params.select(rf.where("predict"), include_root=False)
    others = params.select(~rf.where("predict"), include_root=False)

    assert predicted == [params.requests["/label"]]
    assert sorted(map(str, (*predicted, *others))) == sorted(map(str, nodes))
    for selector in (rf.where("type"), ~rf.where("type")):
        with pytest.raises(TypeError, match=r"where\('type'\) selects boolean attributes, but node '/.*' has str"):
            params.select(selector, include_root=False)


def test_schema_select_returns_nodes_and_accepts_boolean_predicates():
    model = rf.Model(preset="small", amount=rf.Number, memo=rf.Number(active=False), d_model=16)
    params = model.schema

    active = params.select(rf.where("active"), include_root=False)
    inactive = params.select(~rf.where("active"), include_root=False)

    assert isinstance(active, list)
    assert active == [params.requests["/amount"]]
    assert inactive == [params.requests["/memo"]]

    model.update(rf.where("name") == "memo", predict=True)
    assert params.requests["/memo"].predict is True
    assert params.select(rf.where("reconstruct"), include_root=False) == []

    with pytest.raises(TypeError, match="Python 'not where"):
        not rf.where("active")


def test_model_update_can_deactivate_and_reactivate_leaf_nodes():
    model = rf.Model(preset="small", amount=rf.Number, memo=rf.Number(active=False, hide=0.5, embed=True), d_model=16)
    params = model.schema

    assert "/memo" in params.requests
    assert "/memo" not in params.active_requests
    assert "/memo" in model.nodes
    assert params.embed == []
    inactive = model.select(lambda node: getattr(node, "active", True) is False)
    assert inactive[0].address == "/memo"

    model.update(rf.where("name") == "memo", active=True)

    assert "/memo" in params.requests
    assert "/memo" in params.active_requests
    assert "/memo" in model.nodes
    assert params.embed == ["/memo"]


def test_model_update_applies_validated_values_before_rebuilding_modules():
    model = rf.Model(preset="small", label=rf.Category(topk=[2]), d_model=16)
    address = "/label"
    before = model.nodes[address]

    model.update(rf.where("name") == "label", topk=[100, 3, 2])

    request = model.schema.requests[address]
    assert request.topk == [2, 3, 100]
    assert model.nodes[address] is not before
    assert model.nodes[address].embedder.size == before.embedder.size
    assert model.nodes[address].embedder.embeddings[TensorKey.content.name].num_embeddings == before.embedder.size


def test_model_update_disables_attention_without_removing_reduction() -> None:
    model = rf.Model(
        d_model=8,
        mixer=rf.Transformer(n_layers=2),
        n_heads=2,
        items=rf.Branch(length=3, first=rf.Number, second=rf.Number, reduction=rf.Attention(n_outputs=2)),
    )
    address = "/items"
    before = model.nodes[address].encoder
    reduction = {name: value.detach().clone() for name, value in before.pool.state_dict().items()}
    assert before.coordinate_encoder is not None
    assert len(before.encoder) == 1

    model.update(rf.where("address") == address, attention=False, mixer=None)

    encoder = model.nodes[address].encoder
    assert model.schema.branches[address].attention is False
    assert encoder.coordinate_encoder is None
    assert len(encoder.encoder) == 0
    assert model.schema.branches[address].reduction == rf.Attention(n_outputs=2)
    assert encoder.pool.state_dict().keys() == reduction.keys()
    for name, value in encoder.pool.state_dict().items():
        assert value.equal(reduction[name])


def test_model_update_uses_current_schema_after_a_direct_attribute_edit():
    model = rf.Model(preset="small", amount=rf.Number, d_model=16)
    predicate = rf.where("name") == "amount"

    assert model.select(predicate) == [model.schema.requests["/amount"]]

    request = model.schema.requests["/amount"]
    request.name = "renamed"

    model.update(predicate, weight=2.0)

    assert request.weight == 1.0
    assert "/amount" not in model.schema.requests
    assert "/renamed" in model.schema.requests
    assert "/amount" not in model.nodes
    assert "/renamed" in model.nodes


def test_model_extend_appends_fields_under_one_selected_array_and_rebuilds_modules():
    model = rf.Model(preset="small", transactions=rf.Branch(amount=rf.Number, length=4), d_model=16)
    params = model.schema

    model.extend(rf.where("address") == "/transactions", risk_score=rf.Number)

    assert "/transactions/risk_score" in params.requests
    assert "/transactions/risk_score" in model.nodes


def test_model_extend_appends_category_field_and_preserves_existing_vocabulary():
    model = rf.Model(preset="small", label=rf.Category, d_model=16)

    label_vocab = model.nodes["/label"].embedder.vocab
    label_vocab.extend(["alpha", "beta"])

    model.extend(rf.where("address") == "/", caretaker=rf.Category)

    assert "/caretaker" in model.schema.requests
    assert "/caretaker" in model.nodes
    assert model.nodes["/label"].embedder.vocab.snapshot() == ["alpha", "beta"]
    assert model.nodes["/caretaker"].embedder.vocab.snapshot() == []


def test_model_extend_defaults_to_root_when_only_one_array_matches():
    model = rf.Model(preset="small", amount=rf.Number, d_model=16)

    model.extend(risk_score=rf.Number)

    assert "/risk_score" in model.schema.requests
    assert "/risk_score" in model.nodes


def test_model_delete_removes_nodes_permanently_and_rebuilds_modules():
    model = rf.Model(preset="small", amount=rf.Number, risk_score=rf.Number, d_model=16)
    params = model.schema

    model.delete(rf.where("name") == "risk_score")

    assert "/risk_score" not in params.requests
    assert "/risk_score" not in model.nodes


def test_model_delete_rejects_removing_the_final_request():
    model = rf.Model(preset="small", amount=rf.Number, d_model=16)

    with pytest.raises(ValueError, match="every request"):
        model.delete(rf.where("name") == "amount")


def test_model_reset_reinitializes_runtime_node_without_changing_schema():
    model = rf.Model(preset="small", amount=rf.Number, d_model=16)
    before = model.nodes["/amount"]

    model.reset(rf.where("name") == "amount")

    assert model.nodes["/amount"] is not before
    assert "/amount" in model.schema.requests


def test_model_reset_keeps_replaced_nodes_in_evaluation_mode():
    model = rf.Model(preset="small", amount=rf.Number, d_model=16).eval()

    model.reset(rf.where("name") == "amount")

    assert not any(module.training for module in model.modules())


def test_model_override_temporarily_updates_schema_and_rebuilds_modules():
    model = rf.Model(preset="small", amount=rf.Number, d_model=16)
    before = model.nodes["/amount"]

    with model.override(rf.where("name") == "amount", active=False):
        assert "/amount" not in model.schema.active_requests
        assert model.nodes["/amount"] is not before

    assert "/amount" in model.schema.active_requests


def test_model_override_mask_restores_original_policy():
    model = rf.Model(preset="small", amount=rf.Number(hide=0.25), d_model=16)
    request = model.schema.requests["/amount"]

    with model.override(rf.where("name") == "amount", predict=True):
        assert request.predict is True

    assert request.hide == 0.25


def test_model_override_length_restores_an_unbounded_branch():
    model = rf.Model(d_model=8, n_heads=2, items=rf.Branch(sku=rf.Category), label=rf.Category(predict=True))
    branch = model.schema.branches["/items"]

    with model.override(rf.where("name") == "items", length=4):
        assert (branch.length, branch.overflow) == (4, rf.Overflow.tail)

    assert (branch.length, branch.overflow) == (None, rf.Overflow.tail)
    model.schema.post_bind_validate()


def test_model_mutations_are_blocked_inside_training_loop_lock():
    model = rf.Model(preset="small", amount=rf.Number, d_model=16)
    lock = rf.MutationLockCallback()

    lock.on_train_start(trainer=None, pl_module=model)
    try:
        with pytest.raises(RuntimeError, match="active loop: train"):
            model.update(rf.where("name") == "amount", weight=2.0)
    finally:
        lock.on_train_end(trainer=None, pl_module=model)

    model.update(rf.where("name") == "amount", weight=2.0)
    assert model.schema.requests["/amount"].weight == 2.0


def test_python_mask_collections_require_tuples_and_failed_edits_preserve_schema():
    with pytest.raises((TypeError, ValueError)):
        rf.Number(hide=["hidden", 0.3])
    with pytest.raises((TypeError, ValueError)):
        rf.Branch(value=rf.Number, hide=["hidden", 0.3])
    with pytest.raises(BeartypeCallHintParamViolation):
        rf.Model(preset="small", value=rf.Number, hide=["hidden", 0.3])
    model = rf.Model(preset="small", value=rf.Number(hide=("hidden", 0.3)))
    before = model.schema.model_dump(mode="json")
    with pytest.raises((TypeError, ValueError)):
        model.update(rf.where("name") == "value", hide=["other"])
    assert model.schema.model_dump(mode="json") == before
    assert rf.Schema.model_validate(before).requests["/value"].hide == ("hidden", 0.3)


def test_singleton_root_rejects_reconstruction_spans():
    with pytest.raises((TypeError, ValueError)):
        rf.Model(preset="small", task=rf.reconstruct(rate=0.5, span=2), value=rf.Number)


@pytest.mark.parametrize("override", [{"task": rf.reconstruct()}, {"ignore": "value"}])
def test_resolved_schema_rejects_root_policy_overrides(override):
    schema = rf.Schema.from_tree(d_model=8, n_heads=2, value=rf.Number)
    with pytest.raises(TypeError, match="schema cannot be combined"):
        rf.Model(schema=schema, **override)


def test_nodes_without_heads_take_the_heads_of_their_parent():
    schema = rf.Schema.from_tree(
        d_model=12,
        n_heads=2,
        events=rf.Branch(length=4, value=rf.Number, parts=rf.Branch(length=2, n_heads=6, size=rf.Number(predict=True))),
    )
    assert schema.branches["/events"].n_heads == schema.requests["/events/value"].n_heads == 2
    assert schema.branches["/events/parts"].n_heads == schema.requests["/events/parts/size"].n_heads == 6
    assert "n_heads" not in schema.branches["/events"].model_fields_set
    schema.extend(rf.where("address") == "/events/parts", extra=rf.Number)
    assert schema.requests["/events/parts/extra"].n_heads == 6
