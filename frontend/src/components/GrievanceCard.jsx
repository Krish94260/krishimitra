const GrievanceCard = ({ data }) => {
  if (!data) return null

  return (
    <div style={{
      background   : "#fff",
      border       : "1px solid #e0e0e0",
      borderRadius : "12px",
      padding      : "16px",
      margin       : "0 16px 12px",
      boxShadow    : "0 1px 3px rgba(0,0,0,0.1)",
    }}>
      <div style={{ fontWeight: "bold", color: "#c0392b", marginBottom: "8px" }}>
        🏛️ Grievance Routing Result
      </div>

      <div style={{ marginBottom: "6px" }}>
        <span style={{ color: "#555", fontSize: "13px" }}>Ministry: </span>
        <strong style={{ fontSize: "14px" }}>{data.predicted_ministry}</strong>
      </div>

      <div style={{ marginBottom: "6px" }}>
        <span style={{ color: "#555", fontSize: "13px" }}>Confidence: </span>
        <strong style={{ color: "#27ae60" }}>
          {(data.confidence * 100).toFixed(0)}%
        </strong>
        <span style={{ color: "#555", fontSize: "13px", marginLeft: "12px" }}>
          Est. resolution: <strong>{data.expected_days} days</strong>
        </span>
      </div>

      <div style={{ marginTop: "10px" }}>
        <div style={{ fontSize: "13px", color: "#555", marginBottom: "4px" }}>
          Next steps:
        </div>
        {data.next_steps.map((step, i) => (
          <div key={i} style={{
            fontSize     : "13px",
            color        : "#333",
            padding      : "3px 0",
            borderBottom : i < data.next_steps.length - 1 ? "1px solid #f0f0f0" : "none",
          }}>
            → {step}
          </div>
        ))}
      </div>
    </div>
  )
}

export default GrievanceCard