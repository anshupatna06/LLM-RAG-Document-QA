import { useState, useEffect, useRef } from "react"
import { askQuestion } from "../../services/api"
import VoiceButton from "../shared/VoiceButton"
import MessageList from "../shared/MessageList"
import WelcomeBox from "../shared/WelcomeBox"


// function getWelcomeContent(business, client) {

//   const data = {
//     hotel: {
//       title: `Welcome to ${client} AASHRAM AI Concierge`,
//       description: [
//         "Ask about rooms, dining & services.",
//         "Get instant answers."
//       ],
//       suggestions: [
//         "Check-in time?",
//         "Food menu?",
//         "Room availability?",
//         "WiFi & parking?"
//       ]
//     },

//     restaurant: {
//       title: `Welcome to ${client} Restaurant Assistant`,
//       description: [
//         "Explore menu, dishes, and services.",
//         "Ask about timings and availability."
//       ],
//       suggestions: [
//         "What are popular dishes?",
//         "What are opening hours?",
//         "Do you have vegetarian options?",
//         "Do you serve late night food?"
//       ]
//     },

//     clinic: {
//       title: `Welcome to ${client} Clinic Assistant`,
//       description: [
//         "Ask about services, doctors, and timings.",
//         "Get quick healthcare information."
//       ],
//       suggestions: [
//         "What are consultation hours?",
//         "Do you offer diagnostic services?",
//         "Are appointments available?",
//         "Do you provide health checkups?"
//       ]
//     }
//   }

//   return data[business] || data["hotel"]
// }


const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || "https://llm-rag-document-qa-3.onrender.com"

export default function ChatWindow({business, client, adminSidebarOpen, setAdminSidebarOpen, explorePanelOpen, setExplorePanelOpen, onOpenExplore}) {

  const [messages, setMessages] = useState([])
  const [loading, setLoading] = useState(false)
  const [suggestions, setSuggestions] = useState([])
  // const [business, setBusiness] = useState("hotel")
  const [uploading, setUploading] = useState(false)

  // const [client, setClient] = useState("")
  const [clients, setClients] = useState([])

  const isEmpty = messages.length === 0
  const chatEndRef = useRef(null)

  const [listening, setListening] = useState(false)

  const [currentContact, setCurrentContact] = useState(null)
  const [roomNumber, setRoomNumber] = useState("")
  const [roomNumberRequired, setRoomNumberRequired] = useState(false)

  // console.log(
  //   "🏨 RENDER → roomNumberRequired:",
  //   roomNumberRequired
  // )

  /* ------------------------------
     LOAD CLIENTS AUTOMATICALLY
  ------------------------------ */

  // useEffect(()=>{

  //   fetch("http://localhost:8000")
  //     .then(res=>res.json())
  //     .then(data=>{

  //       const businessClients = data[business] || []

  //       setClients(businessClients)
  //       setMessages([])
  //       setSuggestions([])
  //       setLoading(false)

  //       if(businessClients.length > 0){
  //         setClient(businessClients[0]) // auto select first
  //       } else {
  //         setClient("")
  //       }

  //     })
  //     .catch(()=>setClients([]))

  // },[business, client])

  useEffect(() => {

    fetch("https://llm-rag-document-qa-3.onrender.com")
      .then(res=>res.json())
      .then(data=>{

        const businessClients = data[business] || []

        setClients(businessClients)
        setMessages([])
        setSuggestions([])
        setLoading(false)

        // 🔥 ONLY auto-select if client NOT already set
        if(!client && businessClients.length > 0){
          setClient(businessClients[0])
        }

      })
      .catch(()=>setClients([]))

  }, [business])   // 🔥 REMOVE client from dependency


  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" })
  }, [messages, loading])



  const startListening = () => {

    alert("Please allow microphone access for voice feature")

    const SpeechRecognition =
      window.SpeechRecognition || window.webkitSpeechRecognition

    if (!SpeechRecognition) {
      alert("Speech recognition not supported in this browser")
      return
    }

    const recognition = new SpeechRecognition()

    recognition.lang = "hi-en" // 🔥 supports Hindi + Hinglish
    recognition.interimResults = false
    recognition.continous = false
    recognition.maxAlternatives = 1


    // setListening(true)

    // recognition.start()

    recognition.onstart = () => {
      console.log("🎤 Listening started")
    }

    recognition.onspeechstart = () => {
      console.log("🗣️ User started speaking")
    }

    recognition.onresult = (event) => {
      const text = event.results[0][0].transcript
      console.log("🎤 Heard:", text)

      setListening(false)

      sendMessage(text) // 🔥 directly send to your pipeline
      console.log("VOICE TEXT:", transcript)
    }

    recognition.onerror = (event) => {
      console.error("🎤 Speech Error:", event.error)
      setListening(false)
    
      if (event.error === "not-allowed") {
        alert("Please allow microphone access")
      } else if (event.error === "no-speech") {
        alert("No speech detected, try again")
      } else {
        alert("Voice error: " + event.error)
      }
    }

    recognition.onend = () => {
      setListening(false)
    }

    setListening(true)
    recognition.start()
  }


  /* ------------------------------
     SEND MESSAGE
  ------------------------------ */

  const speakText = (text) => {

    if (! text) return

    const speech = new SpeechSynthesisUtterance(text)

    // 🔥 Detect Hindi
    if (/[\u0900-\u097F]/.test(text)) {
      speech.lang = "hi-en"
    } else {
    speech.lang = "en-IN"
    }

    window.speechSynthesis.speak(speech)
  }

  const sendMessage = async (text) => {

    if(!text || !client) return

    // setRoomNumber("")
    setRoomNumberRequired(false)

    const newMessages = [
      ...messages,
      { role: "user", content: text }
    ]

    setMessages(newMessages)
    setLoading(true)
    setSuggestions([])

    try {

      const data = await askQuestion(text, business, client)

      setCurrentContact(data.contact)

      if (data.room_number) {
        setRoomNumber(data.room_number)
      }

      setRoomNumberRequired(
        data.room_number_required === true
      )

      setMessages([
        ...newMessages,
        {
          role: "assistant",
          content: data.answer || "I cannot find this information in the provided documents.",
          actions:data.actions || []
        }
      ])

      speakText(data.answer)

      

      setSuggestions(data.suggestions || [])

    } catch (error) {

      setMessages([
        ...newMessages,
        {
          role: "assistant",
          content: "Something went wrong while processing your request."
        }
      ])
    }

    setLoading(false)
  }

  /* ------------------------------
     BUSINESS CHANGE
  ------------------------------ */

  const handleBusinessChange = (e) => {

    const newBusiness = e.target.value

    setBusiness(newBusiness)
    setMessages([])
    setSuggestions([])
  }

  /* ------------------------------
     DOCUMENT UPLOAD (FIXED)
  ------------------------------ */

  const uploadDocument = async (file) => {

    if(!file || !client) return

    const formData = new FormData()
    formData.append("file", file)

    setUploading(true)

    try {

      await fetch(`https://llm-rag-document-qa-3.onrender.com/${business}/${client}/upload`, {
        method: "POST",
        body: formData
      })

      alert(`Document uploaded for ${business}/${client}`)

    } catch (err) {

      alert("Upload failed")

    }

    setUploading(false)
  }


  // const handleAction = (action) => {

  //   if(action.type === "call"){
  //     window.location.href = "tel:+917488713865"   // hotel number
  //   }

  //   if(action.type === "assist_wifi"){
  //     sendMessage("I need help connecting to wifi")
  //   }

  //   if(action.type === "request_towel"){
  //     sendMessage("Please send a towel to my room")
  //   }

  //   if(action.type === "menu"){
  //     sendMessage("Show me the food menu")
  //   }

  //   if(action.type === "order_food"){
  //     sendMessage("I want to order food")
  //   }
  // }

  const getOrCreateGuestSessionToken = async (room) => {
    const storageKey = `guest-session:${business}:${client}:${room}`
    const existingToken = sessionStorage.getItem(storageKey)

    if (existingToken) {
      return { token: existingToken, storageKey }
    }

    const response = await fetch(
      `${API_BASE_URL}/${encodeURIComponent(business)}/${encodeURIComponent(client)}/guest-sessions`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ room_number: room }),
      }
    )

    const data = await response.json().catch(() => ({}))

    if (!response.ok) {
      const detail = typeof data.detail === "string"
        ? data.detail
        : JSON.stringify(data.detail || "Could not start a guest session")
      throw new Error(detail)
    }

    if (!data.guest_session_token) {
      throw new Error("Guest-session response did not contain a token")
    }

    sessionStorage.setItem(storageKey, data.guest_session_token)
    return { token: data.guest_session_token, storageKey }
  }









  // const handleAction = (action) => {

  //   const phone = currentContact?.phone
  //   const isMobile = /iPhone|Android/i.test(navigator.userAgent)
  //   const whatsapp = currentContact?.whatsapp

  //   // 📞 CALL
  //   if (action.type === "call") {
  //     if(isMobile){
  //       window.location.href = `tel:${phone}`
  //     }else{
  //       alert("please call using your phone.")
  //     }
  //   }

  //   // 💬 WHATSAPP
  //   if (action.type === "whatsapp") {

  //     console.log("🚀 WHATSAPP ACTION TRIGGERED")
  //     console.log("ACTION SENT TO BACKEND:", action)
  //     console.log("BUSINESS VALUE:", business);
  //     console.log("CLIENT VALUE:", client);

  //     console.log(
  //       "FINAL SERVICE REQUEST URL:",
  //       `http://localhost:8000/${business}/${client}/service-request`
  //     );

  //     fetch(`http://localhost:8000/${business}/${client}/service-request`, {

  //       method: "POST",

  //       headers: {
  //         "Content-Type": "application/json"
  //       },

  //       body: JSON.stringify({

  //         room: roomNumber || "unknown",
  //         request: action.request_type || "general",
  //         quantity: action.quantity ?? 1,
  //         unit: action.unit ?? null,
  //         display_text: 
  //           action.display_text ||
  //           action.request_type ||
  //           "General Request"
  //       })
  //     })
  //     .then(async res => {

  //       const data = await res.json()

  //       console.log(
  //         "SERVICE REQUEST STATUS:",
  //         res.status
  //       )

  //       console.log(
  //         "FULL SERVICE REQUEST RESPONSE:",
  //         data
  //       )

  //       if (!res.ok) {

  //         throw new Error(
  //           data.detail
  //             ? JSON.stringify(data.detail)
  //             : "Failed to create service request"
  //         )
  //       }

  //       return data
  //     })

  //     .then(data => {

  //       if (!data.request?.request_id) {

  //         throw new Error(
  //           "Backend response does not contain request.request_id"
  //       )
  //     }

  //       setMessages(prev => [

  //         ...prev,

  //         {
  //           role: "assistant",
  //           content:
  //             // `✅ Request submitted successfully (${data.request.request_id})`
  //             `✨ Your request is confirmed. Our team will take care of it shortly.`
  //         }

  //       ])
  //     })
  //     .catch(err => console.log("REQUEST ERROR:", err))

  //     if (!currentContact?.whatsapp){
  //       alert("whatsapp contact not available")
  //       return
  //     }

  //     const cleanNumber = currentContact?.whatsapp?.replace("+", "")
  //     let safeMessage = action.message || "Hello, I need help."
  //     if (roomNumber.trim()){
  //       safeMessage = `Room ${roomNumber}: ${safeMessage}`
  //     }

  //     const message = encodeURIComponent(safeMessage)
      

  //     const url = `https://wa.me/${cleanNumber}?text=${message}`

  //     console.log("WHATSAPP URL:", url)
  //     console.log("ACTION:", action)
  //     console.log("CONTACT:", currentContact)

  //     window.open(url, "_blank")
  //   }

  //   // 🤖 INTERNAL ACTION
  //   if (action.type === "assist_wifi") {
  //     // alert(
  //     //   "Please open your device WiFi settings and connect to the hotel WiFi network. If you still need help, contact reception."
  //     // )
  //     // return

  //     setMessages(prev => [
  //       ...prev,
  //       {
  //           role: "assistant",
  //           content:
  //             "Please open your device WiFi settings and connect to the hotel WiFi network. If you still face issues, contact reception."
  //       }
  //   ])

  //   return
  //   }
  // }


  const handleAction = async (action) => {
    const phone = currentContact?.phone
    const isMobile = /iPhone|Android/i.test(navigator.userAgent)
    const whatsapp = currentContact?.whatsapp

    // CALL
    if (action.type === "call") {
      if (isMobile && phone) {
        window.location.href = `tel:${phone}`
      } else {
        alert("Please call using your phone.")
      }
      return
    }

    // WHATSAPP + tracked guest service request
    if (action.type === "whatsapp") {
      const room = roomNumber.trim()

      if (!room) {
        setMessages((prev) => [
          ...prev,
          {
            role: "assistant",
            content: "Please enter your room number before submitting this request.",
          },
        ])
        return
      }

      // Open WhatsApp synchronously during the click handler so popup blockers
      // are less likely to block it while the API calls are running.
      if (whatsapp) {
        const cleanNumber = whatsapp.replace("+", "")
        let safeMessage = action.message || "Hello, I need help."
        safeMessage = `Room ${room}: ${safeMessage}`
        const url = `https://wa.me/${cleanNumber}?text=${encodeURIComponent(safeMessage)}`
        window.open(url, "_blank", "noopener,noreferrer")
      } else {
        alert("WhatsApp contact is not available. Your service request will still be submitted.")
      }

      try {
        console.log("STEP 1: Creating/retrieving guest session");

        const { token, storageKey } = await getOrCreateGuestSessionToken(room)
        console.log("STEP 2: Guest session acquired");
        const response = await fetch(
          `${API_BASE_URL}/${encodeURIComponent(business)}/${encodeURIComponent(client)}/service-requests`,
          {
            method: "POST",
            headers: {
              "Content-Type": "application/json",
              "X-Guest-Session-Token": token,
            },
            body: JSON.stringify({
              room_number: room,
              request_type: action.request_type || "general",
              quantity: action.quantity ?? 1,
              unit: action.unit ?? null,
              category: action.category || action.request_type || "general",
              description:
                action.description ||
                action.display_text ||
                action.request_type ||
                "General Request",
              display_text:
                action.display_text ||
                action.request_type ||
                "General Request",
            }),
          }
        )
        console.log("STEP 3: Service request response received:", response.status);

        const data = await response.json().catch(() => ({}))

        if (!response.ok) {
          // Do not keep a token that the backend has rejected as invalid/expired.
          if (response.status === 401) {
            sessionStorage.removeItem(storageKey)
          }

          const detail = typeof data.detail === "string"
            ? data.detail
            : JSON.stringify(data.detail || "Failed to create service request")
          throw new Error(detail)
        }

        if (!data.request?.request_id) {
          throw new Error("Backend response did not contain request.request_id")
        }

        setMessages((prev) => [
          ...prev,
          {
            role: "assistant",
            content: "✨ Your request is confirmed. Our team will take care of it shortly.",
          },
        ])
      } catch (error) {
        console.error("SERVICE REQUEST ERROR:", error)
        setMessages((prev) => [
          ...prev,
          {
            role: "assistant",
            content: `I could not submit your service request: ${error.message}`,
          },
        ])
      }
      return
    }

    // INTERNAL WIFI HELP
    if (action.type === "assist_wifi") {
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content:
            "Please open your device Wi-Fi settings and connect to the hotel Wi-Fi network. If you still face issues, contact reception.",
        },
      ])
    }
  }

  console.log("CONTACT:", currentContact)

  return (

    

    <div className="chat-container">

      

      <div className="top-bar">
        <button onClick={()=>setAdminSidebarOpen(prev => !prev)}>
          ☰
        </button>
        {/* <h2>{business} assistant</h2> */}

        <div className="hotel-brand">
          <img
            src="/hotels/Gardenia/logo.png"
            alt="Gardenia Spa & Resort logo"
            className="hotel-logo"
            onError={(e) => {
              e.currentTarget.style.display = "none"
            }}
          />

          <div className="hotel-brand-text">
            <span className="Hotel-Name">
              Gardenia Spa & Resort
            </span>
            <span className="hotel-subtitle">
              AI Guest Assistant
            </span>
          </div>
        </div>
      </div>

      <button
        className="mobile-explore-trigger"
        onClick={() => setExplorePanelOpen(true)}
        aria-label="Explore nearby"
      >
        📍 
      </button>


      {isEmpty && (

        <WelcomeBox
          business={business}
          client={client}
          sendMessage={sendMessage}
          onOpenExplore={onOpenExplore}
        />

      )}


      
      {/* CHAT MESSAGES */}

      <MessageList
        messages={messages}
        handleAction={handleAction}
        chatEndRef={chatEndRef}
      />

      

      {loading && <div className="thinking">🤖 Assistant is thinking...</div>}

      {/* SUGGESTIONS */}

      {suggestions.length > 0 && (

        <div className="suggestions">

          {suggestions.map((s,i)=>(

            <button key={i} onClick={()=>sendMessage(s)}>
              {s}
            </button>

          ))}

        </div>

      )}

      
    
      <div className = "input-container">

        {roomNumberRequired && (
          <input
            type="text"
            placeholder="Enter room number"
            value={roomNumber}
            onChange={(e) => setRoomNumber(e.target.value)}
            className="room-input"
          />
        )}

        {/* INPUT */}
        <input
          className="message-input"
          placeholder={`Ask the ${business}/${client} assistant...`}
          onKeyDown={(e)=>{

            if(e.key==="Enter"){

              const text = e.target.value.trim()

              if(!text) return

              sendMessage(text)

              e.target.value=""
            }

          }}
        />

        {/* 🎤 MIC BUTTON */}
        <VoiceButton
          listening={listening}
          startListening={startListening}
        />

      </div>
    </div>
  )
}
