#!/usr/bin/env python
from random import randint
from pydantic import BaseModel
from crewai.flow import Flow, listen, start
from openai import OpenAI
from pydub import AudioSegment
from pydub.utils import make_chunks
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
client = OpenAI()


class MeetingMinState(BaseModel):
    transcript: str = ""
    meeting_mins: str = ""


class MeetingMinFlow(Flow[MeetingMinState]):

    @start()
    def transcribe_meaning(self):
        print("Generating Transcript")
        SCRIPT_DIR = Path(__file__).parent
        audio_path = str(SCRIPT_DIR / "EarningsCall.wav")

        audio = AudioSegment.from_file(audio_path, format='wav')

        chunk_length_ms = 60000
        chunks = make_chunks(audio,chunk_length_ms)

        full_transcription = ""

        for i, chunk in enumerate(chunks):
            print(f"Transcribing chunk {i+1}/{len(chunks)}")
            chunk_path = f"chunk{i}.wav"
            chunk.export(chunk_path, format="wav")
        
        
            with open(chunk_path, "rb") as audio_file:


                transcription = client.audio.transcriptions.create(
                    model="gpt-4o-transcribe", 
                    file=audio_file
                )
                full_transcription += transcription.text + ""


        self.state.transcript = full_transcription




def kickoff():
    MeetingFlow = MeetingMinFlow()
    MeetingFlow.kickoff()



if __name__ == "__main__":
    kickoff()
