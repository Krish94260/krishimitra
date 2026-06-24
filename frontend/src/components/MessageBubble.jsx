
const MessageBubble = ({ message }) => {
  const isUser = message.role === "user"

  return (
    <div style={{
      display        : "flex",
      justifyContent : isUser ? "flex-end" : "flex-start",
      marginBottom   : "12px",
      padding        : "0 16px",
    }}>
      {/* Avatar for assistant */}
      {!isUser && (
        <div style={{
          width           : "36px",
          height          : "36px",
          borderRadius    : "50%",
          background      : "#25a244",
          display         : "flex",
          alignItems      : "center",
          justifyContent  : "center",
          marginRight     : "8px",
          flexShrink      : 0,
          fontSize        : "18px",
        }}>
          🌾
        </div>
      )}

      <div style={{ maxWidth: "75%" }}>
        {/* Message bubble */}
        <div style={{
          background   : isUser ? "#dcf8c6" : "#ffffff",
          borderRadius : isUser ? "18px 18px 4px 18px" : "18px 18px 18px 4px",
          padding      : "10px 14px",
          boxShadow    : "0 1px 2px rgba(0,0,0,0.1)",
          fontSize     : "15px",
          lineHeight   : "1.5",
          color        : "#111",
        }}>
          {message.content}

          {/* Loading dots */}
          {message.loading && (
            <span style={{ color: "#999" }}> ...</span>
          )}
        </div>

        {/* Source cards below assistant message */}
        {!isUser && message.sources && message.sources.length > 0 && (
          <div style={{ marginTop: "6px" }}>
            {message.sources.slice(0, 2).map((s, i) => (
              <div key={i} style={{
                background   : "#f8f9fa",
                border       : "1px solid #e0e0e0",
                borderRadius : "8px",
                padding      : "6px 10px",
                marginTop    : "4px",
                fontSize     : "12px",
                color        : "#555",
              }}>
                📚 <strong>{s.crop}</strong> · {s.state} · {s.query_type}
                <div style={{
                  marginTop  : "2px",
                  color      : "#777",
                  fontStyle  : "italic",
                  fontSize   : "11px",
                }}>
                  "{s.original_question.slice(0, 60)}..."
                </div>
              </div>
            ))}
          </div>
        )}

        {/* Disclaimer */}
        {!isUser && message.disclaimer && (
          <div style={{
            fontSize   : "11px",
            color      : "#999",
            marginTop  : "4px",
            paddingLeft: "4px",
          }}>
            ⚠️ {message.disclaimer}
          </div>
        )}
      </div>
    </div>
  )
}

export default MessageBubble