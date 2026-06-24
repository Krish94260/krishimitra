import { useState, useRef, useEffect } from "react"
import axios from "axios"
import MessageBubble from "./components/MessageBubble"
import GrievanceCard from "./components/GrievanceCard"

const API_URL = "http://localhost:8000"

const STATES = [
  "", "Uttar Pradesh", "Madhya Pradesh", "Maharashtra",
  "Rajasthan", "Gujarat",
]

const CROPS = [
  "", "Wheat", "Paddy (Dhan)", "Maize", "Soybean",
  "Cotton", "Mustard", "Tomato", "Others",
]

export default function App() {
  const [messages,      setMessages]      = useState([
    {
      role   : "assistant",
      content: "नमस्ते! मैं KrishiMitra हूं 🌾\n\nआप मुझसे खेती के बारे में कोई भी सवाल पूछ सकते हैं — हिंदी, मराठी, गुजराती या English में।\n\nHello! I am KrishiMitra. Ask me any farming question in Hindi, Marathi, Gujarati or English.",
    }
  ])
  const [input,         setInput]         = useState("")
  const [loading,       setLoading]       = useState(false)
  const [selectedState, setSelectedState] = useState("")
  const [selectedCrop,  setSelectedCrop]  = useState("")
  const [mode,          setMode]          = useState("query") // "query" or "grievance"
  const [grievanceData, setGrievanceData] = useState(null)

  const bottomRef    = useRef(null)
  const inputRef     = useRef(null)

  // Auto-scroll to bottom on new message
  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" })
  }, [messages, grievanceData])

  const sendMessage = async () => {
    if (!input.trim() || loading) return

    const userMessage = input.trim()
    setInput("")
    setGrievanceData(null)

    // Add user message
    setMessages(prev => [...prev, { role: "user", content: userMessage }])

    // Add loading placeholder
    setMessages(prev => [...prev, {
      role: "assistant", content: "जवाब ढूंढ रहा हूं...", loading: true
    }])
    setLoading(true)

    try {
      if (mode === "query") {
        // Farming question
        const res = await axios.post(`${API_URL}/query`, {
          question: userMessage,
          state   : selectedState || undefined,
          crop    : selectedCrop  || undefined,
        })

        setMessages(prev => [
          ...prev.slice(0, -1), // remove loading
          {
            role      : "assistant",
            content   : res.data.answer,
            sources   : res.data.sources,
            disclaimer: res.data.disclaimer,
          }
        ])

      } else {
        // Grievance routing
        const res = await axios.post(`${API_URL}/route-grievance`, {
          grievance_text: userMessage,
          state         : selectedState || undefined,
        })

        setMessages(prev => [
          ...prev.slice(0, -1),
          {
            role   : "assistant",
            content: `आपकी शिकायत के लिए सही मंत्रालय मिल गया। नीचे देखें।`,
          }
        ])
        setGrievanceData(res.data)
      }

    } catch (err) {
      setMessages(prev => [
        ...prev.slice(0, -1),
        {
          role   : "assistant",
          content: "माफ करें, कुछ गड़बड़ हुई। कृपया दोबारा कोशिश करें।\nSorry, something went wrong. Please try again.",
        }
      ])
    }

    setLoading(false)
    inputRef.current?.focus()
  }

  const handleKeyDown = (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault()
      sendMessage()
    }
  }

  return (
    <div style={{
      display       : "flex",
      flexDirection : "column",
      height        : "100vh",
      maxWidth      : "480px",
      margin        : "0 auto",
      background    : "#fff",
      boxShadow     : "0 0 20px rgba(0,0,0,0.1)",
    }}>

      {/* Header */}
      <div style={{
        background  : "#25a244",
        color       : "#fff",
        padding     : "14px 16px",
        display     : "flex",
        alignItems  : "center",
        gap         : "10px",
      }}>
        <div style={{ fontSize: "28px" }}>🌾</div>
        <div>
          <div style={{ fontWeight: "bold", fontSize: "17px" }}>KrishiMitra</div>
          <div style={{ fontSize: "12px", opacity: 0.85 }}>
            कृषि सहायक · Powered by 5.6 Lakh KCC Records
          </div>
        </div>
      </div>

      {/* Mode toggle */}
      <div style={{
        display        : "flex",
        background     : "#f5f5f5",
        borderBottom   : "1px solid #e0e0e0",
      }}>
        {["query", "grievance"].map(m => (
          <button key={m} onClick={() => setMode(m)} style={{
            flex          : 1,
            padding       : "10px",
            border        : "none",
            background    : mode === m ? "#25a244" : "transparent",
            color         : mode === m ? "#fff" : "#555",
            fontWeight    : mode === m ? "bold" : "normal",
            cursor        : "pointer",
            fontSize      : "13px",
            transition    : "all 0.2s",
          }}>
            {m === "query" ? "🌱 Farming Question" : "📋 File Grievance"}
          </button>
        ))}
      </div>

      {/* Filters */}
      <div style={{
        display      : "flex",
        gap          : "8px",
        padding      : "8px 12px",
        background   : "#fafafa",
        borderBottom : "1px solid #e0e0e0",
      }}>
        <select
          value={selectedState}
          onChange={e => setSelectedState(e.target.value)}
          style={{
            flex        : 1,
            padding     : "6px 8px",
            borderRadius: "8px",
            border      : "1px solid #ddd",
            fontSize    : "13px",
            background  : "#fff",
          }}
        >
          <option value="">All States</option>
          {STATES.filter(Boolean).map(s => (
            <option key={s} value={s}>{s}</option>
          ))}
        </select>

        {mode === "query" && (
          <select
            value={selectedCrop}
            onChange={e => setSelectedCrop(e.target.value)}
            style={{
              flex        : 1,
              padding     : "6px 8px",
              borderRadius: "8px",
              border      : "1px solid #ddd",
              fontSize    : "13px",
              background  : "#fff",
            }}
          >
            <option value="">All Crops</option>
            {CROPS.filter(Boolean).map(c => (
              <option key={c} value={c}>{c}</option>
            ))}
          </select>
        )}
      </div>

      {/* Messages */}
      <div style={{
        flex      : 1,
        overflowY : "auto",
        padding   : "16px 0 8px",
        background: "#e5ddd5",
      }}>
        {messages.map((msg, i) => (
          <MessageBubble key={i} message={msg} />
        ))}

        {/* Grievance result card */}
        {grievanceData && <GrievanceCard data={grievanceData} />}

        <div ref={bottomRef} />
      </div>

      {/* Input area */}
      <div style={{
        padding    : "10px 12px",
        background : "#f0f0f0",
        display    : "flex",
        gap        : "8px",
        alignItems : "flex-end",
      }}>
        <textarea
          ref={inputRef}
          value={input}
          onChange={e => setInput(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder={
            mode === "query"
              ? "अपना सवाल लिखें... / Type your question..."
              : "अपनी शिकायत लिखें... / Describe your grievance..."
          }
          rows={1}
          style={{
            flex        : 1,
            padding     : "10px 14px",
            borderRadius: "22px",
            border      : "none",
            fontSize    : "15px",
            resize      : "none",
            outline     : "none",
            background  : "#fff",
            boxShadow   : "0 1px 2px rgba(0,0,0,0.1)",
            lineHeight  : "1.4",
          }}
        />
        <button
          onClick={sendMessage}
          disabled={!input.trim() || loading}
          style={{
            width       : "44px",
            height      : "44px",
            borderRadius: "50%",
            border      : "none",
            background  : input.trim() && !loading ? "#25a244" : "#ccc",
            color       : "#fff",
            fontSize    : "20px",
            cursor      : input.trim() && !loading ? "pointer" : "default",
            display     : "flex",
            alignItems  : "center",
            justifyContent: "center",
            transition  : "background 0.2s",
            flexShrink  : 0,
          }}
        >
          ➤
        </button>
      </div>
    </div>
  )
}