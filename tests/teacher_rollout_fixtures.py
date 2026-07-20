from DiffusionVLexer.teacher_rollout_schema import make_block_rollout_record, make_step


def valid_rollout_record():
    steps = [
        make_step(
            step_index=0,
            selected_expanded_position=10,
            block_size=8,
            gold_token_id=102,
            predicted_token_id=102,
            predicted_token_confidence=0.9,
            gold_token_confidence=0.9,
            entropy=0.2,
            correctness=True,
            remaining_mask_count=1,
            candidate_scores=[
                {
                    "expanded_position": 8,
                    "local_position": 0,
                    "predicted_token_id": 101,
                    "predicted_token_confidence": 0.2,
                    "gold_token_id": 101,
                    "gold_token_confidence": 0.2,
                },
                {
                    "expanded_position": 10,
                    "local_position": 2,
                    "predicted_token_id": 102,
                    "predicted_token_confidence": 0.9,
                    "gold_token_id": 102,
                    "gold_token_confidence": 0.9,
                },
            ],
            state_after_selected_gold_token_id=102,
            unrevealed_positions_after=[8],
        ),
        make_step(
            step_index=1,
            selected_expanded_position=8,
            block_size=8,
            gold_token_id=101,
            predicted_token_id=201,
            predicted_token_confidence=0.3,
            gold_token_confidence=0.1,
            entropy=0.4,
            correctness=False,
            remaining_mask_count=0,
            candidate_scores=[
                {
                    "expanded_position": 8,
                    "local_position": 0,
                    "predicted_token_id": 201,
                    "predicted_token_confidence": 0.3,
                    "gold_token_id": 101,
                    "gold_token_confidence": 0.1,
                }
            ],
            state_after_selected_gold_token_id=101,
            unrevealed_positions_after=[],
        ),
    ]
    return make_block_rollout_record(
        example_id="toy",
        teacher_checkpoint={"model_ref": "toy"},
        block_size=8,
        block_id=1,
        eligible_positions=[8, 10],
        steps=steps,
        aligned_eos_positions=[15],
        noneligible_unchanged=True,
        previous_clean_blocks_unchanged=True,
        teacher_forward_count=2,
        prefill_forward_count=1,
        store_forward_count=1,
        teacher_forward_shapes={
            "cur_block_inputs_embeds": [1, 8, 4],
            "logits": [1, 8, 32000],
        },
    )
