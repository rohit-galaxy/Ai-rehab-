def test_monitoring_aggregates(client, patient_h, physio_h):
    body = {"exercise_id": "mini_squat", "model_version": "tcn:pose_v2", "windows": 10, "exercise_mismatch": 2,
            "fault_disagreements": {"trunk_lean": 3}, "mean_latency_ms": 2.0, "mean_visibility": 0.8}
    client.post("/api/ai/shadow", json=body, headers=patient_h)
    client.post("/api/ai/chat", json={"message": "I have chest pain"}, headers=patient_h)
    m = client.get("/api/ai/physio/monitoring", headers=physio_h).json()
    assert m["shadow"][0]["exercise_mismatch_rate"] == 0.2
    assert m["shadow"][0]["fault_disagreement_per_window"] == 0.3
    assert m["guardrail_hits"] == 1 and m["chat_messages"] == 1
    assert client.get("/api/ai/physio/monitoring", headers=patient_h).status_code == 403
