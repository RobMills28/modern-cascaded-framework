import React, { useState, useRef } from 'react';
import { Card } from "./ui/card";
import { Button } from "./ui/button";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "./ui/select";
import { AlertCircle, Upload, Loader2, Film, AudioWaveform, Zap, FileText } from 'lucide-react';
import { Alert, AlertDescription } from "./ui/alert";
import { Progress } from "./ui/progress";

// Language list from my original code
const LANGUAGES = {
  'eng': { name: 'English', flag: '🇬🇧' },
  'cmn': { name: 'Chinese (Mandarin)', flag: '🇨🇳' },
  'yue': { name: 'Cantonese', flag: '🇭🇰' },
  'jpn': { name: 'Japanese', flag: '🇯🇵' },
  'kor': { name: 'Korean', flag: '🇰🇷' },
  'fra': { name: 'French', flag: '🇫🇷' },
  'spa': { name: 'Spanish', flag: '🇪🇸' },
  'deu': { name: 'German', flag: '🇩🇪' },
  'ita': { name: 'Italian', flag: '🇮🇹' },
  'rus': { name: 'Russian', flag: '🇷🇺' },
  'ell': { name: 'Greek', flag: '🇬🇷' },
};

const VideoTranslator = () => {
  const [file, setFile] = useState(null);
  const [fileUrl, setFileUrl] = useState(null);
  const [targetLanguage, setTargetLanguage] = useState('cmn');
  const [isProcessing, setIsProcessing] = useState(false);
  const [progress, setProgress] = useState(0);
  const [processPhase, setProcessPhase] = useState('');
  const [error, setError] = useState('');
  const [result, setResult] = useState(null);
  const [resultTranscripts, setResultTranscripts] = useState({ source: '', target: '' });
  const [applyLipSync, setApplyLipSync] = useState(true);
  const [useVoiceCloningVideo, setUseVoiceCloningVideo] = useState(true);
  const [sourceLanguage, setSourceLanguage] = useState('eng');
  
  const originalMediaRef = useRef(null);
  const translatedMediaRef = useRef(null);

  const handleFileUpload = (e) => {
    const uploadedFile = e.target.files?.[0];
    if (!uploadedFile) return;

    if (!uploadedFile.type.startsWith('video/')) {
      setError('Please upload a valid video file.');
      return;
    }
    
    if (uploadedFile.size > 150 * 1024 * 1024) {
      setError('File max 150MB.');
      return;
    }

    setFile(uploadedFile);
    if (fileUrl) URL.revokeObjectURL(fileUrl);
    setFileUrl(URL.createObjectURL(uploadedFile));
    setError(''); 
    setResult(null); 
    setResultTranscripts({ source: '', target: '' });
    setProgress(0); 
    setProcessPhase('');
  };

  const handleTranslate = async () => {
    if (!file) { setError('Please upload a file.'); return; }
    if (!targetLanguage) { setError('Please select a target language.'); return; }

    setIsProcessing(true); 
    setProgress(0); 
    setProcessPhase('Preparing...'); 
    setError(''); 
    setResult(null); 
    setResultTranscripts({ source: '', target: ''});

    const formData = new FormData();
    formData.append('video', file);
    formData.append('target_language', targetLanguage);
    formData.append('backend', 'cascaded');
    formData.append('source_language', sourceLanguage);
    formData.append('apply_lip_sync', applyLipSync ? 'true' : 'false');
    formData.append('use_voice_cloning', useVoiceCloningVideo ? 'true' : 'false');

    const endpoint = 'http://localhost:5001/process-video';

    try {
      const response = await fetch(endpoint, { method: 'POST', body: formData });

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      while (true) {
        const { done, value } = await reader.read();
        if (done) {
          setProcessPhase(prev => error || prev.includes('Error') ? prev : 'Final video processed.');
          if(!error) setProgress(100);
          break;
        }
        buffer += decoder.decode(value, { stream: true });
        const messages = buffer.split('\n\n');
        buffer = messages.pop() || '';
        for (const message of messages) {
          if (message.trim().startsWith('data: ')) {
            try {
              const data = JSON.parse(message.trim().slice(6));
              if (data.error) {
                  setError(data.error + (data.details ? `: ${data.details}` : ''));
                  setProcessPhase(`Error: ${data.phase || 'processing'}`);
                  setIsProcessing(false);
                  return;
              }
              if (data.progress !== undefined) setProgress(data.progress);
              if (data.phase) setProcessPhase(data.phase);
              if (data.result) {
                const byteChars = atob(data.result);
                const byteNums = new Array(byteChars.length);
                for (let i = 0; i < byteChars.length; i++) byteNums[i] = byteChars.charCodeAt(i);
                const byteArr = new Uint8Array(byteNums);
                const videoBlob = new Blob([byteArr], { type: 'video/mp4' });
                if (result) URL.revokeObjectURL(result);
                setResult(URL.createObjectURL(videoBlob));
                setProcessPhase('Video ready!');
                setProgress(100);
              }
              if (data.transcripts) setResultTranscripts(data.transcripts);
            } catch (e) {
                console.error('SSE parse error:', e, "Message:", message);
                if (!error) setError("Error processing server response.");
            }
          }
        }
      }
    } catch (err) {
        setError(err.message);
        console.error("Translate error:", err);
        setProcessPhase('Failed.');
    } finally {
        setIsProcessing(false);
    }
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-background via-background to-violet-50/10 dark:to-violet-950/5 p-4">
      <div className="max-w-7xl mx-auto">
        {/* Header */}
        <div className="mb-8">
          <div className="flex flex-col md:flex-row md:items-center justify-between mb-6">
            <div className="flex items-center space-x-4 mb-4 md:mb-0">
              <div className="w-12 h-12 bg-gradient-to-br from-violet-500 to-purple-500 rounded-xl flex items-center justify-center shadow-lg shadow-violet-500/25">
                <Film className="w-6 h-6 text-white" />
              </div>
              <div>
                <h1 className="text-3xl bg-gradient-to-r from-foreground to-violet-600 bg-clip-text text-transparent">
                  Cascaded Video Translation System
                </h1>
                <p className="text-muted-foreground">
                  CosyVoice + NLLB + Whisper + Wav2Lip Pipeline for Identity-Preserved Speech Translation
                </p>
              </div>
            </div>
          </div>
          
          {error && (
            <Alert variant="destructive" className="mb-6 border-red-200 dark:border-red-800 bg-red-50/50 dark:bg-red-950/20">
              <AlertCircle className="h-4 w-4" />
              <AlertDescription>{error}</AlertDescription>
            </Alert>
          )}
        </div>

        {/* Video Interface */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-8 mb-8">
          {/* Original Video */}
          <Card className="border-0 bg-background/60 backdrop-blur-sm shadow-lg">
            <div className="p-6">
              <div className="flex items-center space-x-3 mb-6">
                <div className="w-8 h-8 bg-gradient-to-br from-gray-100 to-gray-200 dark:from-gray-800 dark:to-gray-700 rounded-lg flex items-center justify-center">
                  <Film className="w-4 h-4 text-gray-600 dark:text-gray-400" />
                </div>
                <h3 className="text-lg">Original Video</h3>
              </div>
              
              <div className="w-full bg-gradient-to-br from-gray-50 to-gray-100/50 dark:from-gray-900/50 dark:to-gray-800/50 rounded-xl border border-gray-200/50 dark:border-gray-700/50 aspect-video flex items-center justify-center overflow-hidden transition-all duration-300">
                {fileUrl ? (
                  <video ref={originalMediaRef} src={fileUrl} className="w-full h-full object-contain rounded-xl" controls />
                ) : (
                  <label className="cursor-pointer flex flex-col items-center justify-center p-8 h-full hover:bg-gray-100/50 dark:hover:bg-gray-800/50 transition-colors rounded-xl group">
                    <div className="w-16 h-16 bg-gradient-to-br from-gray-200 to-gray-300 dark:from-gray-700 dark:to-gray-600 rounded-2xl flex items-center justify-center mb-4 group-hover:scale-110 transition-transform">
                      <Upload className="w-8 h-8 text-gray-600 dark:text-gray-400" />
                    </div>
                    <span className="text-lg text-gray-600 dark:text-gray-400 mb-2">Upload Video</span>
                    <span className="text-xs text-muted-foreground">MP4, AVI, MOV up to 150MB</span>
                    <input type="file" className="hidden" accept="video/*" onChange={handleFileUpload} />
                  </label>
                )}
              </div>
              {fileUrl && (
                <div className="mt-4 p-3 bg-background/80 rounded-lg">
                  <p className="text-xs text-muted-foreground truncate">{file?.name}</p>
                </div>
              )}
            </div>
          </Card>

          {/* Translated Video */}
          <Card className="border-0 bg-background/60 backdrop-blur-sm shadow-lg">
            <div className="p-6">
              <div className="flex items-center space-x-3 mb-6">
                <div className="w-8 h-8 bg-gradient-to-br from-violet-100 to-purple-100 dark:from-violet-900/30 dark:to-purple-900/30 rounded-lg flex items-center justify-center">
                  <Film className="w-4 h-4 text-violet-600 dark:text-violet-400" />
                </div>
                <h3 className="text-lg">
                  {targetLanguage && LANGUAGES[targetLanguage] 
                    ? `${LANGUAGES[targetLanguage].flag} ${LANGUAGES[targetLanguage].name} Translation` 
                    : 'Translated Video'}
                </h3>
              </div>
              
              <div className="w-full bg-gradient-to-br from-violet-50/50 to-purple-50/50 dark:from-violet-950/20 dark:to-purple-950/20 rounded-xl border border-violet-200/50 dark:border-violet-800/50 aspect-video flex items-center justify-center overflow-hidden transition-all duration-300">
                {result ? (
                  <video ref={translatedMediaRef} src={result} className="w-full h-full object-contain rounded-xl" controls />
                ) : (
                  <div className="flex flex-col items-center justify-center text-center space-y-4 p-8">
                    {isProcessing ? (
                      <>
                        <div className="relative">
                          <div className="w-16 h-16 bg-gradient-to-br from-violet-500 to-purple-500 rounded-full flex items-center justify-center shadow-lg shadow-violet-500/25">
                            <Loader2 className="w-8 h-8 animate-spin text-white" />
                          </div>
                          <div className="absolute inset-0 rounded-full bg-gradient-to-br from-violet-500 to-purple-500 opacity-25 animate-ping"></div>
                        </div>
                        <div className="space-y-2">
                          <p className="text-lg">{processPhase || "Processing..."}</p>
                          {progress > 0 && (
                            <div className="w-48">
                              <Progress value={progress} className="h-2 [&>div]:bg-gradient-to-r [&>div]:from-violet-500 [&>div]:to-purple-500"/>
                              <p className="text-xs text-muted-foreground mt-1 text-center">{progress}% complete</p>
                            </div>
                          )}
                        </div>
                      </>
                    ) : (
                      <div className="space-y-4">
                        <div className="w-16 h-16 bg-gradient-to-br from-violet-200 to-purple-200 dark:from-violet-800 dark:to-purple-800 rounded-2xl flex items-center justify-center">
                          <Film className="w-8 h-8 text-violet-600 dark:text-violet-400" />
                        </div>
                        <div className="space-y-2">
                          <p className="text-muted-foreground">Translated video will appear here</p>
                          <p className="text-xs text-muted-foreground">Upload a video and select settings to begin</p>
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </div>
            </div>
          </Card>
        </div>

        {/* Controls */}
        {fileUrl && (
          <Card className="border-0 bg-background/60 backdrop-blur-sm shadow-lg">
            <div className="p-6 space-y-6">
              <div className="flex items-center space-x-3 mb-4">
                <div className="w-8 h-8 bg-gradient-to-br from-blue-100 to-indigo-100 dark:from-blue-900/30 dark:to-indigo-900/30 rounded-lg flex items-center justify-center">
                  <Zap className="w-4 h-4 text-blue-600 dark:text-blue-400" />
                </div>
                <h3 className="text-lg">Translation Settings</h3>
              </div>
              
              <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
                <Select value={sourceLanguage} onValueChange={setSourceLanguage} disabled={isProcessing}>
                  <SelectTrigger className="w-full h-12 bg-background border-gray-200 dark:border-gray-700 hover:border-violet-300 dark:hover:border-violet-600 transition-colors">
                    <SelectValue placeholder="Select source language" />
                  </SelectTrigger>
                  <SelectContent>
                    {Object.entries(LANGUAGES).map(([code, { name, flag }]) => (
                      <SelectItem key={code} value={code} className="h-12">
                        <div className="flex items-center space-x-3">
                          <span className="text-lg">{flag}</span>
                          <span>{name}</span>
                        </div>
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>

                <Select value={targetLanguage} onValueChange={setTargetLanguage} disabled={isProcessing}>
                  <SelectTrigger className="w-full h-12 bg-background border-gray-200 dark:border-gray-700 hover:border-violet-300 dark:hover:border-violet-600 transition-colors">
                    <SelectValue placeholder="Select target language" />
                  </SelectTrigger>
                  <SelectContent>
                    {Object.entries(LANGUAGES).map(([code, { name, flag }]) => (
                      <SelectItem key={code} value={code} className="h-12">
                        <div className="flex items-center space-x-3">
                          <span className="text-lg">{flag}</span>
                          <span>{name}</span>
                        </div>
                      </SelectItem>
                    ))}
                  </SelectContent>
                </Select>

                <div className="flex items-center justify-center space-x-6">
                  <div className="flex items-center space-x-3">
                    <input
                      type="checkbox"
                      id="lip-sync-toggle"
                      checked={applyLipSync}
                      onChange={(e) => setApplyLipSync(e.target.checked)}
                      disabled={isProcessing}
                      className="form-checkbox h-5 w-5 text-violet-600 rounded border-gray-300 focus:ring-violet-500 cursor-pointer"
                    />
                    <label htmlFor="lip-sync-toggle" className="text-sm font-medium text-foreground whitespace-nowrap flex items-center cursor-pointer">
                      Apply Lip Sync 
                      <Zap size={16} className={`ml-2 ${applyLipSync ? "text-yellow-500" : "text-muted-foreground"}`}/>
                    </label>
                  </div>
                  <div className="flex items-center space-x-3">
                    <input
                      type="checkbox"
                      id="voice-cloning-video-toggle"
                      checked={useVoiceCloningVideo}
                      onChange={(e) => setUseVoiceCloningVideo(e.target.checked)}
                      disabled={isProcessing}
                      className="form-checkbox h-5 w-5 text-violet-600 rounded border-gray-300 focus:ring-violet-500 cursor-pointer"
                    />
                    <label htmlFor="voice-cloning-video-toggle" className="text-sm font-medium text-foreground whitespace-nowrap flex items-center cursor-pointer">
                      Preserve Voice 
                      <AudioWaveform size={16} className={`ml-2 ${useVoiceCloningVideo ? "text-violet-500" : "text-muted-foreground"}`} />
                    </label>
                  </div>
                </div>
              </div>
              
              <Button
                className="w-full h-12 bg-gradient-to-r from-violet-600 to-purple-600 hover:from-violet-700 hover:to-purple-700 text-white shadow-lg shadow-violet-500/25 transition-all duration-300 hover:shadow-xl hover:shadow-violet-500/30"
                disabled={!file || !targetLanguage || isProcessing}
                onClick={handleTranslate}
              >
                {isProcessing ? (
                  <div className="flex items-center space-x-2">
                    <Loader2 className="w-5 h-5 animate-spin" />
                    <span>{processPhase || "Processing..."}</span>
                  </div>
                ) : (
                  <div className="flex items-center space-x-2">
                    <Film className="w-5 h-5" />
                    <span>Translate Video</span>
                  </div>
                )}
              </Button>
            </div>
          </Card>
        )}

        {/* Transcripts */}
        {resultTranscripts.source && (
          <Card className="mt-8 border-0 bg-background/60 backdrop-blur-sm shadow-lg">
            <div className="p-6">
              <div className="flex items-center space-x-3 mb-6">
                <div className="w-8 h-8 bg-gradient-to-br from-green-100 to-emerald-100 dark:from-green-900/30 dark:to-emerald-900/30 rounded-lg flex items-center justify-center">
                  <FileText className="w-4 h-4 text-green-600 dark:text-green-400" />
                </div>
                <h3 className="text-lg">Transcripts</h3>
              </div>
              
              <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                <div>
                  <h4 className="text-sm font-medium mb-3 text-muted-foreground">Original</h4>
                  <Card className="max-h-40 overflow-y-auto p-4 bg-gray-50 dark:bg-gray-900/50 border-gray-200 dark:border-gray-700">
                    <p className="text-sm leading-relaxed">{resultTranscripts.source}</p>
                  </Card>
                </div>
                <div>
                  <h4 className="text-sm font-medium mb-3 text-muted-foreground">
                    Translated ({LANGUAGES[targetLanguage]?.name})
                  </h4>
                  <Card className="max-h-40 overflow-y-auto p-4 bg-violet-50 dark:bg-violet-950/20 border-violet-200 dark:border-violet-800">
                    <p className="text-sm leading-relaxed">{resultTranscripts.target}</p>
                  </Card>
                </div>
              </div>
            </div>
          </Card>
        )}
      </div>
    </div>
  );
};

export default VideoTranslator;