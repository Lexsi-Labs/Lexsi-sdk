from __future__ import annotations
from datetime import datetime, timedelta
import io
from io import BytesIO
from typing import Optional, List, Dict, Any, Union, Literal
from urllib.parse import urlencode

import httpx
from lexsi_sdk.common.types import BatchCPUInstanceType, DedicatedGPUNodeValues, InferenceCompute, InferenceSettings
from pydantic import BaseModel, StrictBool, validate_call
import plotly.graph_objects as go
import base64
from PIL import Image
from lexsi_sdk.common.types import InferenceCompute, InferenceSettings
from lexsi_sdk.common.utils import fetch_event_metrics, normalize_schedule_times, poll_events, raise_with_cleanup, extract_uploaded_path
from lexsi_sdk.common.xai_uris import (
    AVAILABLE_GUARDRAILS_URI,
    CONFIGURE_GUARDRAILS_URI,
    DELETE_GUARDRAILS_URI,
    FETCH_EVENTS,
    FINETUNE_MODEL_URI,
    LIST_CURATION_RUNS_URI,
    RUN_CURATION_URI,
    GET_AVAILABLE_TEXT_MODELS_URI,
    SEARCH_TEXT_MODELS_URI,
    GET_WORKSPACES_DETAILS_URI,
    GET_WORKSPACES_URI,
    GET_GUARDRAILS_URI,
    INITIALIZE_TEXT_MODEL_URI,
    LIST_DATA_CONNECTORS,
    LOGS_URI,
    MESSAGES_URI,
    MODEL_LOGS_URI,
    PRUNING_MODEL_URI,
    QUANTIZE_MODELS_URI,
    SESSIONS_URI,
    STOP_EVENT_URI,
    TEXT_MODEL_INFERENCE_SETTINGS_URI,
    TRACES_URI,
    UPDATE_ACTIVE_INFERENCE_MODEL_URI,
    UPDATE_GUARDRAILS_STATUS_URI,
    UPLOAD_DATA_FILE_URI,
    UPLOAD_DATA_URI,
    UPLOAD_FILE_DATA_CONNECTORS,
    RUN_CHAT_COMPLETION,
    RUN_IMAGE_GENERATION,
    RUN_CREATE_EMBEDDING,
    RUN_COMPLETION,
    GENERATE_TEXT_CASE_URI,
    GUARDRAILS_APPLY_TO_MODEL,
    GUARDRAILS_RUN,
    GUARDRAILS_REMOVE_FROM_MODEL,
    CATALOG_URI,
    CATALOG_SCORERS_URI,
    CATALOG_ADAPTERS_URI,
    CATALOG_ANNOTATORS_URI,
    CATALOG_GUARD_PROFILES_URI,
    EVALS_RUN_URI,
    EVALS_REJUDGE_URI,
    EVALS_ADD_MODEL_URI,
    EVALS_VALIDATE_URI,
    EVALS_CONFIGS_URI,
    EVALS_CONFIG_URI,
    RUNS_URI,
    RUNS_STATUS_URI,
    RUNS_PREDICTIONS_URI,
    COMPARE_URI,
    BENCHMARKS_URI,
    BENCHMARKS_RUN_URI,
    EVALS_RUN_ALL_URI,
    EVALS_SETTINGS_URI,
    BENCHMARKS_RUN_ALL_URI,
)
from lexsi_sdk.core.project import Project
import pandas as pd

from lexsi_sdk.core.utils import (
    build_list_data_connector_url,
    _validate_sample_fields,
    _with_legacy_prediction_fields,
)
import json
from typing import Iterator
from uuid import UUID, uuid4
from IPython.display import SVG, display

class TextProject(Project):
    """Specialized project abstraction for text and LLM-based workloads. Supports sessions, messages, traces, guardrails, and token-level explainability."""

    def sessions(self, page: Optional[int] = 1) -> pd.DataFrame:
        """Return a DataFrame listing all conversation sessions for this text project.
        Each row corresponds to a single session metadata record.

        :return: a DataFrame containing the conversation session metadata
        """
        res = self.api_client.get(f"{SESSIONS_URI}?project_name={self.project_name}&page={page}")
        if not res["success"]:
            raise Exception(res.get("details"))

        return pd.DataFrame(res.get("details").get("sessions"))

    def messages(self, session_id: str, page: Optional[int] = 1) -> pd.DataFrame:
        """Return a DataFrame listing all messages in a given session. Requires the session_id.
        Each row corresponds to a single message record.

        :param session_id: UUID of the session
            (e.g., 10f2510c-17dd-4b99-8926-ef4625513a2f).
        :return: a DataFrame containing all messages for the specified session
        """
        res = self.api_client.get(
            f"{MESSAGES_URI}?project_name={self.project_name}&session_id={session_id}&page={page}"
        )
        if not res["success"]:
            raise Exception(res.get("details"))

        return pd.DataFrame(res.get("details").get("session_messages"))

    def traces(self, trace_id: str) -> pd.DataFrame:
        """Retrieve the execution traces for a given trace ID and return them as a DataFrame.
        Each row corresponds to a single trace record.

        :param trace_id: UUID of the trace
            (e.g., 10f2510c-17dd-4b99-8926-ef4625513a2f).
        :return: a DataFrame containing the execution traces for the specified trace ID
        """
        res = self.api_client.get(
            f"{TRACES_URI}?project_name={self.project_name}&trace_id={trace_id}"
        )
        if not res["success"]:
            raise Exception(res.get("details"))

        return pd.DataFrame(res.get("details"))

    def guardrails(self) -> pd.DataFrame:
        """List all guardrails currently configured for the project.
        Returns a DataFrame describing each guardrail and its configuration.

        :return: a DataFrame containing the configured guardrails and their details
        """
        res = self.api_client.get(
            f"{GET_GUARDRAILS_URI}?project_name={self.project_name}"
        )
        if not res["success"]:
            raise Exception(res.get("details"))

        return pd.DataFrame(res.get("details"))

    def update_guardrail_status(self, group_id: str, status: Literal["active", "inactive"]) -> str:
        """Update the status (active or inactive) of a specified guardrail.
        Requires the guardrail_id and a boolean status value.

        :param group_id: ID of the guardrail group
        :param status: Status of the guardrail ("active" or "inactive")
        :return: a response indicating the result of the update operation
        """

        payload = {
            "group_id": group_id,
            "status": status,
        }
        if self.organization_id:
            payload["organization_id"] = self.organization_id
        res = self.api_client.post(UPDATE_GUARDRAILS_STATUS_URI, payload=payload)
        if not res["success"]:
            raise Exception(res.get("details"))

        return res.get("details")

    def delete_guardrail(self, guardrail_id: str) -> str:
        """Delete a guardrail from the project using its ID.
        Returns the API response message.

        :param guardrail_id: ID of the guardrail
        :return: a response indicating the result of the delete operation
        """
        payload = {
            "project_name": self.project_name,
            "guardrail_id": guardrail_id,
        }
        res = self.api_client.post(DELETE_GUARDRAILS_URI, payload=payload)
        if not res["success"]:
            raise Exception(res.get("details"))

        return res.get("details")

    def available_guardrails(self) -> pd.DataFrame:
        """Return a DataFrame of all guardrails available to configure in this project.
        Each row describes a single guardrail type.

        :return: a DataFrame containing all available guardrail types
        """
        res = self.api_client.get(AVAILABLE_GUARDRAILS_URI)
        if not res["success"]:
            raise Exception(res.get("details"))

        return pd.DataFrame(res.get("details"))

    def configure_guardrail(
        self,
        guardrail_name: str,
        guardrail_config: dict,
        model_name: str,
        apply_on: str,
    ) -> dict:
        """Configure a new guardrail in the project.
        Requires the guardrail name, a configuration dictionary, the model name, and where to apply it (input or output).

        :param guardrail_name: Name of the guardrail.
        :param guardrail_config: Configuration dictionary for the guardrail.
        :param model_name: Name of the model to which the guardrail applies.
        :param apply_on: Specifies when to apply the guardrail ("input" or "output").
        :return: The response details from the API.
        """
        payload = {
            "name": guardrail_name,
            "config": guardrail_config,
            "model_name": model_name,
            "apply_on": apply_on,
            "project_name": self.project_name,
        }
        res = self.api_client.post(CONFIGURE_GUARDRAILS_URI, payload)
        if not res["success"]:
            raise Exception(res.get("details"))

        return res.get("details")

    def initialize_text_model(
        self, 
        model_provider: str, 
        model_name: str, 
        model_task_type: Optional[str] = None, 
        model_architecture: Optional[str] = None,  
        inference_compute: Optional[InferenceCompute] = None,
        inference_settings: Optional[InferenceSettings] = None,
        assets: Optional[dict] = None,
        requirements_file: Optional[str] = None,
        app_file: Optional[str] = None,
        model_url: Optional[str] = None,
        source_workspace_name: Optional[str] = None,
        source_project_name: Optional[str] = None,
    ) -> str:
        """Initialize a text model for the project, specifying the model provider, model name, task type, model type (classification/regression), inference compute settings, inference settings, and optional assets. Polls for completion and returns when done.

        :param model_provider: model provider name for initialization
            **Model Providers**
            - ``Hugging Face``
            - ``OpenAI``
            - ``Anthropic``
            - ``Groq``
            - ``Grok``
            - ``Gemini``
            - ``Together``
            - ``Replicate``
            - ``Mistral``
            - ``AWS Bedrock``
            - ``Open Router``
            - ``Lexsi``
            - ``Self Hosted``

        :param model_name: name of the model to be initialized
            (e.g., meta-llama/Llama-3.2-1B-Instruct).
            For Self Hosted, this is the model ID returned by the server's /v1/models endpoint.

        :param model_task_type: task type of model. Required for all providers except Lexsi and Self Hosted.
            **Model Task Types**
            - ``question-answering``
            - ``summarization``
            - ``text-classification``
            - ``text-generation``
            - ``text2text-generation``
            - ``token-classification``

        :param model_architecture: architecture of the model to be initialized. Required for all providers except Lexsi and Self Hosted.
            **Model Architecture**
            - ``bert``
            - ``llm``

        :param inference_compute: inference compute configuration used to run the model during inference
            (e.g., CPU/GPU type, memory, replicas, and other hardware or scaling settings).
            Required for the Hugging Face provider models, not required for other providers
        :type inference_compute: InferenceCompute | None

        :param inference_settings: inference runtime settings.
            Required for the Hugging Face provider models, not required for other providers
        :type inference_settings: InferenceSettings | None

        :param assets: assets required for the model, including provider credentials, access tokens,
            or other secrets needed at runtime
            (e.g., {"HF_TOKEN":"hf_njbjkfdsnjfkdnskbfk"}).
            For Self Hosted, use {"SELF_HOSTED_API_KEY": "<api-key>"} if the server requires authentication.

        :param requirements_file: file path for the requirements file
            a YAML file defining the runtime environment, including base Docker image,
            system-level dependencies, and Python packages required for model deployment.
            Not required for the transformers serverless inference engine.

            Example::
                image: nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04
                system_packages:
                    - build-essential
                python_packages:
                    - fastapi>=0.115.5
                    - uvicorn>=0.30.6
                    - transformers==4.52.3
                    - pydantic>=2.9.2
                    - torch==2.7.0
                    - accelerate==1.8.1

        :param app_file: file path for the app file
            a Python application file that implements the model inference logic,
            including how inputs are processed and how predictions are generated and returned

        :param model_url: URL of the OpenAI-compatible server. Required for Self Hosted provider.

        :param source_workspace_name: workspace name where the source project exists. Required for Lexsi provider.

        :param source_project_name: display name of the source project to import from. Required for Lexsi provider.
            The SDK resolves this to the internal project name automatically.

        :return: response
        """
        data = {
            "model_provider": model_provider,
            "model_name": model_name,
            "project_name": self.project_name,
            "assets": assets
        }
        if model_task_type is not None:
            data["model_task_type"] = model_task_type
        if model_architecture is not None:
            data["model_type"] = model_architecture
        if inference_compute is not None:
            data["inference_compute"] = inference_compute
        if inference_settings is not None:
            data["inference_settings"] = inference_settings
        if model_url is not None:
            data["model_url"] = model_url
        if model_provider == "Lexsi":
            if not source_workspace_name:
                raise ValueError("source_workspace_name is required for Lexsi provider.")
            if not source_project_name:
                raise ValueError("source_project_name is required for Lexsi provider.")
            workspaces = self.api_client.get(f"{GET_WORKSPACES_URI}?organization_id={self.organization_id}")
            source_workspace = next(
                filter(
                    lambda w: w.get("user_workspace_name") == source_workspace_name,
                    workspaces.get("details", []),
                ),
                None,
            )
            if not source_workspace:
                raise Exception(f"Source workspace '{source_workspace_name}' not found.")
            workspace = self.api_client.get(
                f"{GET_WORKSPACES_DETAILS_URI}?workspace_name={source_workspace['workspace_name']}"
            )
            source_project = next(
                filter(
                    lambda p: p.get("user_project_name") == source_project_name,
                    workspace.get("data", {}).get("projects", []),
                ),
                None,
            )
            if not source_project:
                raise Exception(f"Source project '{source_project_name}' not found in workspace '{source_workspace_name}'.")
            data["source_project_name"] = source_project["project_name"]
        if inference_compute:
            if inference_compute.get("custom_server_config", {}):
                server_config = normalize_schedule_times(inference_compute["custom_server_config"])
                inference_compute = {**inference_compute, "custom_server_config": server_config}
            data["inference_compute"] = {**inference_compute, "instance_type": inference_compute.get("compute_type")}

        payload ={
            "data": (None,json.dumps(data)),
        }
        if requirements_file:
            payload["requirements_file"] = ("requirements.yaml", open(requirements_file, "rb"))
        if app_file:
            payload["app_file"] = ("app.py", open(app_file, "rb"))
            
        res = self.api_client.file(f"{INITIALIZE_TEXT_MODEL_URI}", payload)
        if not res.get("success"):
            raise Exception(res.get("details", "Model Initialization Failed"))
        poll_events(self.api_client, self.project_name, res["event_id"])

    def search_text_models(
        self,
        provider_name: str,
        model_name: Optional[str] = "",
        key: Optional[str] = None,
        limit: int = 500,
        url: Optional[str] = None,
    ) -> pd.DataFrame:
        """Search for available text models from a given provider.
        Returns a DataFrame of matching models.

        :param provider_name: model provider name to search
            **Model Providers**
            - ``Hugging Face``
            - ``OpenAI``
            - ``Anthropic``
            - ``Groq``
            - ``Grok``
            - ``Gemini``
            - ``Together``
            - ``Replicate``
            - ``Mistral``
            - ``AWS Bedrock``
            - ``Open Router``
            - ``Lexsi``
            - ``Self Hosted``

        :param model_name: optional model name to filter/search for
        :param key: optional API key for the provider (uses configured key if not provided)
        :param limit: maximum number of models to return (default 500, non-negative)
        :param url: optional server URL, required for Self Hosted provider
        :return: a DataFrame of matching models
        """
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a non-negative positive integer.")

        query_params = {
            "provider_name": provider_name,
            "limit": limit,
        }
        if model_name:
            query_params["model_name"] = model_name
        if key:
            query_params["key"] = key
        if url:
            query_params["url"] = url
        if provider_name == "Lexsi":
            query_params["project_name"] = self.project_name
            if self.organization_id:
                query_params["organization_id"] = self.organization_id

        res = self.api_client.get(f"{SEARCH_TEXT_MODELS_URI}?{urlencode(query_params)}")
        if not res["success"]:
            raise Exception(res.get("details", "Failed to search models"))

        df = pd.DataFrame(res.get("details", []))
        if len(df) > limit:
            df = df.head(limit)
        return df

    def model_inference_settings(
        self,
        model_name: str,
        inference_compute: InferenceCompute,
        inference_settings: Optional[InferenceSettings] = None,
        requirements_file: Optional[str] = None,
        app_file: Optional[str] = None
    ) -> str:
        """Configure inference compute and runtime settings for a model.
         Only for Hugging Face provider models

        :param model_name: Name of the model for inference settings update
            (e.g., meta-llama/Llama-3.2-1B-Instruct).

        :param inference_compute: Inference compute configuration for the model.
        :type inference_compute: InferenceCompute | None

        :param inference_settings: Inference runtime settings for the model.
        :type inference_settings: InferenceSettings | None

        :param requirements_file: file path for the requirements file
            a YAML file defining the runtime environment, including base Docker image,
            system-level dependencies, and Python packages required for model deployment.
            Not required for the transformers serverless inference engine.
            Requirements file is needed when updating inference settings for an existing model.

            Example::
                image: nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04
                system_packages:
                    - build-essential
                python_packages:
                    - fastapi>=0.115.5
                    - uvicorn>=0.30.6
                    - transformers==4.52.3
                    - pydantic>=2.9.2
                    - torch==2.7.0
                    - accelerate==1.8.1

        :param app_file: file path for the app file
            a Python application file that implements the model inference logic,
            including how inputs are processed and how predictions are generated and returned

        :return: a response indicating the result of the inference settings configuration
        """
        if "custom_server_config" in inference_compute:
            inference_compute = {
                **inference_compute,
                "custom_server_config": normalize_schedule_times(inference_compute["custom_server_config"]),
            }

        data = {
            "model_name": model_name,
            "project_name": self.project_name,
            "inference_compute": {**inference_compute, "instance_type": inference_compute.get("compute_type")},
            "inference_settings": inference_settings,
        }
        payload ={
            "data": (None,json.dumps(data)),
        }
        if requirements_file:
            payload["requirements_file"] = ("requirements.yaml", open(requirements_file, "rb"))
        if app_file:
            payload["app_file"] = ("app.py", open(app_file, "rb"))
            
        res = self.api_client.file(f"{TEXT_MODEL_INFERENCE_SETTINGS_URI}", payload)
        if not res.get("success"):
            raise Exception(res.get("details", "Failed to update inference settings"))
        
        return res.get("details", "Inference Settings Updated")


    def upload_data(
        self,
        data: str | pd.DataFrame,
        tag: str,
    ) -> str:
        """Upload text data to the project by specifying either a file path or a pandas DataFrame and a tag.
        Handles conversion to CSV for DataFrame uploads and returns the API response.

        :param data: File path or pandas DataFrame containing the rows to upload
        :param tag: Tag to associate with the uploaded data
        :return: a response containing the server’s upload result
        """

        def build_upload_data(data):
            """Prepare file payload from path or DataFrame.

            :param data: File path or DataFrame to convert.
            :return: Tuple or file handle suitable for multipart upload.
            """
            if isinstance(data, str):
                file = open(data, "rb")
                return file
            elif isinstance(data, pd.DataFrame):
                csv_buffer = io.BytesIO()
                data.to_csv(csv_buffer, index=False, encoding="utf-8")
                csv_buffer.seek(0)
                file_name = f"{tag}_sdk_{datetime.now().replace(microsecond=0)}.csv"
                file = (file_name, csv_buffer.getvalue())
                return file
            else:
                raise Exception("Invalid Data Type")

        def upload_file_and_return_path(data, data_type, tag=None) -> str:
            """Upload a file and return the stored path.

            :param data: Data payload (path or DataFrame).
            :param data_type: Type of data being uploaded.
            :param tag: Optional tag.
            :return: File path stored on the server.
            """
            files = {"in_file": build_upload_data(data)}
            res = self.api_client.file(
                f"{UPLOAD_DATA_FILE_URI}?project_name={self.project_name}&data_type={data_type}&tag={tag}",
                files,
            )

            if not res["success"]:
                raise Exception(res.get("details"))
            uploaded_path = extract_uploaded_path(res)

            return uploaded_path

        uploaded_path = upload_file_and_return_path(data, "data", tag)

        payload = {
            "path": uploaded_path,
            "tag": tag,
            "type": "data",
            "project_name": self.project_name,
        }
        res = self.api_client.post(UPLOAD_DATA_URI, payload)

        if not res["success"]:
            raise_with_cleanup(
                Exception(res.get("details")),
                lambda: self.delete_file(uploaded_path),
            )

        return res.get("details")

    def upload_data_dataconnectors(
        self,
        data_connector_name: str,
        tag: str,
        bucket_name: Optional[str] = None,
        file_path: Optional[str] = None,
        dataset_name: Optional[str] = None,
    ) ->  str:
        """Upload text data stored in a configured data connector (such as S3 or GCS).
        Requires the connector name, a tag, and optionally the bucket name and file path.
        Returns the API response.

        :param data_connector_name: Name of the configured data connector
        :param tag: Tag to associate with the uploaded data
        :param bucket_name: Name of the bucket or storage location, if required by the connector
        :param file_path: File path within the connector storage
        :param dataset_name: Optional dataset name to persist the uploaded data
        :return: a response containing the server’s upload result
        """

        def get_connector() -> str | pd.DataFrame:
            """Fetch connector metadata for the requested link service.

            :return: DataFrame of connector info or error string.
            """
            url = build_list_data_connector_url(
                LIST_DATA_CONNECTORS, self.project_name, self.organization_id
            )
            res = self.api_client.post(url)

            if res["success"]:
                df = pd.DataFrame(res["details"])
                filtered_df = df.loc[df["link_service_name"] == data_connector_name]
                if filtered_df.empty:
                    return "No data connector found"
                return filtered_df

            return res["details"]

        connectors = get_connector()
        if isinstance(connectors, pd.DataFrame):
            value = connectors.loc[
                connectors["link_service_name"] == data_connector_name,
                "link_service_type",
            ].values[0]
            ds_type = value

            if ds_type == "s3" or ds_type == "gcs":
                if not bucket_name:
                    return "Missing argument bucket_name"
                if not file_path:
                    return "Missing argument file_path"
        else:
            return connectors

        def upload_file_and_return_path(file_path, data_type, tag=None) -> str:
            """Upload a file from connector storage and return stored path.

            :param file_path: Path within the connector store.
            :param data_type: Type of data being uploaded.
            :param tag: Optional tag for the upload.
            :return: Stored file path returned by the API.
            """
            if not self.project_name:
                return "Missing Project Name"
            query_params = f"project_name={self.project_name}&link_service_name={data_connector_name}&data_type={data_type}&tag={tag}&bucket_name={bucket_name}&file_path={file_path}&dataset_name={dataset_name}"
            if self.organization_id:
                query_params += f"&organization_id={self.organization_id}"
            res = self.api_client.post(f"{UPLOAD_FILE_DATA_CONNECTORS}?{query_params}")
            if not res["success"]:
                raise Exception(res.get("details"))
            uploaded_path = extract_uploaded_path(res)

            return uploaded_path

        uploaded_path = upload_file_and_return_path(file_path, "data", tag)

        payload = {
            "path": uploaded_path,
            "tag": tag,
            "type": "data",
            "project_name": self.project_name,
        }
        res = self.api_client.post(UPLOAD_DATA_URI, payload)

        if not res["success"]:
            raise_with_cleanup(
                Exception(res.get("details")),
                lambda: self.delete_file(uploaded_path),
            )

        return res.get("details")

    def quantize_model(
        self,
        model_name: str,
        quant_name: str,
        quantization_type: str,
        qbit: int,
        node: str,
        region: Optional[str] = None,
        tag: Optional[str] = None,
        input_column: Optional[str] = None,
        no_of_samples: Optional[int] = None,
        assets: Optional[dict] = None,
        max_seq_len: Optional[int] = 512,
        target_layers: Optional[List[str]] = ["Linear"],
        ignore_layers: Optional[List[str]] = ["lm_head"],
        scheme: Optional[str] = None,
        torch_compile: Optional[bool] = False,
        batch_size: Optional[int] = 2,
        apply_kvcache_quant: Optional[bool] = False,
        smoothing_strength: Optional[float] = 0.8
    ):
        """Quantize a trained model to reduce its size and improve inference efficiency.
        Requires the model name, quantization method, quantization type,number of bits, and compute instance type. 
        Optional parameters allow specifying a tag,input column, and number of samples used during quantization.

        :param model_name: Name of the base model to be quantized
        :param quant_name: Name of the quantization method to use
            **Quantization Methods**
            - ``quanto``
            - ``bnb``
            - ``hqq``
            - ``torchao``
            - ``gptq``
            - ``awq``
            - ``llmcomp-awq``
            - ``llmcomp-gptq``
            - ``llmcomp-simple``
            - ``llmcomp-smoothquant``
        :param quantization_type: Type of quantization to apply
            **Quantization Types**
            - ``static``
            - ``dynamic``
        :param qbit: Number of bits to use for quantization
            **Quantization Bits**
            - ``4``
            - ``8``
        :param node: Node name used for performing quantization
        :param tag: Optional tag name to associate with the quantized model
        :param input_column: Optional input column used from the dataset for quantization
        :param no_of_samples: Optional number of samples to use for quantization
        :return: a response indicating the result of the quantization operation
        """
        payload = {
            "project_name": self.project_name,
            "model_name": model_name,
            "quant_name": quant_name,
            "quantization_type": quantization_type,
            "qbit": qbit,
            "instance_type": node,
            "region": region,
            "tag": tag,
            "assets": assets,
            "max_seq_len": max_seq_len,
            "target_layers": target_layers,
            "ignore_layers": ignore_layers,
            "input_column": input_column,
            "no_of_samples": no_of_samples,
            "scheme": scheme,
            "torch_compile": torch_compile,
            "batch_size": batch_size,
            "apply_kvcache_quant": apply_kvcache_quant,
            "smoothing_strength": smoothing_strength
        }

        res = self.api_client.post(QUANTIZE_MODELS_URI, payload)
        if not res["success"]:
            raise Exception(res.get("details"))

        poll_events(self.api_client, self.project_name, res.get("event_id"))

    def chat_completion(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        provider: str,
        session_id: Optional[UUID] = None,
        max_tokens: Optional[int] = None,
        max_completion_tokens: Optional[int] = None,
        stream: Optional[bool] = False,
    ) -> Union[dict, Iterator[str]]:
        """Generate a chat completion using an OpenAI-compliant interface.

        :param model: Name of the model to use for generating the chat completion
        :param messages: List of chat messages, where each message contains a role and content
        :param provider: Model provider (e.g., "OpenAI", "Anthropic")
        :param session_id: Session ID associated with this chat completion, if provided
        :param max_tokens: Maximum number of tokens to generate
        :param max_completion_tokens: Maximum number of tokens to generate for the completion
        :param stream: Whether to stream the response
        :return: a chat completion response dictionary or a streaming iterator of response chunks
        """
        payload = {
            "model": model,
            "messages": messages,
            "stream": stream,
            "project_name": self.project_name,
            "provider": provider,
            "session_id": session_id,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if max_completion_tokens is not None:
            payload["max_completion_tokens"] = max_completion_tokens

        if not stream:
            return self.api_client.post(RUN_CHAT_COMPLETION, payload=payload)

        return self.api_client.stream(
            uri=RUN_CHAT_COMPLETION, method="POST", payload=payload
        )

    def create_embeddings(
        self,
        input: Union[str, List[str]],
        model: str,
        provider: str,
        session_id : Optional[UUID] = None,
    ) -> dict:  
        """Create embeddings using an OpenAI-compliant embeddings interface.

        :param input: Input text or list of text strings to generate embeddings for
        :param model: Name of the model to use for generating embeddings
        :param provider: Model provider (e.g., "OpenAI", "Anthropic")
        :param session_id: Session ID associated with this embeddings request, if provided
        :return: a dictionary containing the embeddings response
        """
        payload = {
            "model": model,
            "input": input,
            "project_name": self.project_name,
            "provider": provider,
            "session_id": session_id,
        }

        res = self.api_client.post(RUN_CREATE_EMBEDDING, payload=payload)
        return res

    def completion(
        self,
        model: str,
        prompt: str,
        provider: str,
        session_id: Optional[UUID] = None,
        max_tokens: Optional[int] = None,
        max_completion_tokens: Optional[int] = None,
        stream: Optional[bool] = False,
    ) -> dict:
        """Generate a text completion using an OpenAI-compliant interface.

        :param model: Name of the model to use for generating the completion
        :param prompt: Input prompt to be provided to the model
        :param provider: Model provider (e.g., "OpenAI", "Anthropic")
        :param session_id: Session ID associated with this completion request, if provided
        :param max_tokens: Maximum number of tokens to generate
        :param stream: Whether to stream the response
        :return: a completion response dictionary or a streaming iterator of response chunks
        """

        payload = {
            "model": model,
            "prompt": prompt,
            "stream": stream,
            "project_name": self.project_name,
            "provider": provider,
            "session_id": session_id,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if max_completion_tokens is not None:
            payload["max_completion_tokens"] = max_completion_tokens
        if not stream:
            return self.api_client.post(RUN_COMPLETION, payload=payload)

        return self.api_client.stream(
            uri=RUN_COMPLETION, method="POST", payload=payload
        )

    def image_generation(
        self,
        model: str,
        prompt: str,
        provider: str,
        session_id : Optional[UUID] = None,
    ) -> dict:
        """Generate images using an OpenAI-compliant image generation interface.

        :param model: Name of the model to use for image generation
        :param prompt: Text prompt describing the image to generate
        :param provider: Model provider (e.g., "OpenAI", "Anthropic")
        :param session_id: Session ID associated with this image generation request, if provided
        :return: a dictionary containing the image generation response
        """

        payload = {
            "model": model,
            "prompt": prompt,
            "project_name": self.project_name,
            "provider": provider,
            "session_id": session_id,
        }

        res = self.api_client.post(RUN_IMAGE_GENERATION, payload=payload)

        return res
    
    def text_generation(
        self,
        model: str,
        prompt: str,
        session_id: Optional[UUID] = None,
        min_tokens: int = 100,
        max_tokens: int = 1024,
        explain_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = 1.0,
        top_k: Optional[int] = 0,
    ) -> dict :
        """Generate an explainable text case using a hosted Lexsi model.

        :param model: Name of the deployed text model.
        :param prompt: Input prompt for generation.
        :param XAI_pods: Dedicated instance type (if applicable).
        :param XAI: Whether to explain the model behavior.
        :param session_id: Optional existing session id.
        :param min_tokens: Minimum tokens to generate.
        :param max_tokens: Maximum tokens to generate.
        :param explain_tokens: Number of tokens to explain.
        :param temperature: Temperature for text generation.
        :param top_p: Top-p sampling parameter.
        :param top_k: Top-k sampling parameter.
        :return: API response with generation details.
        """
        payload = {
            "session_id": session_id,
            "project_name": self.project_name,
            "model": model,
            "prompt": prompt,
            "provider" : "Lexsi",
            "max_tokens": max_tokens,
            "min_tokens": min_tokens,
            "explain_tokens": explain_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
        }
    
        res = self.api_client.post(GENERATE_TEXT_CASE_URI, payload)
        if not res.get("success"):
            raise Exception(res.get("details"))
        return res

    @validate_call
    def update_inference_model_status(self, model_name: str, activate: StrictBool) -> str:
        """Sets the provided model to active for inferencing

        :param model_name: name of the model
        :param activate: Boolean flag to control the model inference state.
                     - True: Activates the model inference.
                     - False: Deactivates the model inference.
        :return: response
        """
        payload = {
            "project_name": self.project_name,
            "model_name": model_name,
            "activate": activate,
        }

        res = self.api_client.post(UPDATE_ACTIVE_INFERENCE_MODEL_URI, payload)

        if not res["success"]:
            raise Exception(res["details"])

        return res.get("details")

    def run_guardrails(self, guardrails: List[Dict[str, Any]], input_data: str) -> dict:
        """Run the provided guardrail flows against the given input.

        :param guardrails: Guardrail flow definitions to execute.
        :param input_data: Input text to validate against the guardrails.
        :return: The API response data.
        """
        payload = {"guardrails": guardrails, "input_data": input_data}
        res = self.api_client.post(GUARDRAILS_RUN, payload=payload)
        if not res["success"]:
            raise Exception(res["details"])
        return dict(res["data"])
    
    def apply_guardrail_to_models(
        self,
        group_id: str,
        model_name: str,
        apply_on: str = "input",
        retry: bool = False,
        retry_attempts: int = 1,
    ) -> dict:
        """Apply an existing organization guardrail to a model in a project.

        :param group_id: Identifier of the guardrail group to apply.
        :param model_name: Name of the model to apply the guardrail to.
        :param apply_on: Whether to apply the guardrail on "input" or "output".
        :param retry: Whether to retry on failure.
        :param retry_attempts: Number of retry attempts.
        :return: The API response details.
        """
        payload = {
            "project_name": self.project_name,
            "group_id": group_id,
            "model_name": model_name,
            "apply_on": apply_on,
            "retry": retry,
            "retry_attempts": retry_attempts,
        }
        if self.organization_id:
            payload["organization_id"] = self.organization_id
        res = self.api_client.post(GUARDRAILS_APPLY_TO_MODEL, payload=payload)
        if not res["success"]:
            raise Exception(res["details"])
        return dict(res["details"])
    

    def finetune_model(
        self,
        model_name: str,
        node: DedicatedGPUNodeValues,
        region: Optional[str] = None,
        assets: Optional[dict] = None,
        config: Optional[dict] = None,
        plot: bool = True,
    ) -> str:
        """Fine-tune a model using the provided training data and settings.

        :param model_name: Name of the new fine-tuned model.
        :param node: Dedicated GPU node configuration for fine-tuning.
        :param assets: Assets required for fine-tuning, such as hugging face secrets.
        :param config: Configuration settings for fine-tuning, including hyperparameters, training settings,
        :param plot: When True (default), live model/system metrics are plotted in
            notebook environments; when False, raw metric summaries are printed
            instead even where plotting is possible.
        :return: response with fine-tuning details.
        """
        
        payload  = {
            "project_name": self.project_name,
            "model_name": model_name,
            "assets": assets,
            "config": config,
            "compute": {
                "node": node,
                "region": region
            }
        }
        res = self.api_client.post(FINETUNE_MODEL_URI, payload)

        if not res["success"]:
            raise Exception(res.get("details", "Model Fine-tuning Failed"))

        poll_events(self.api_client, self.project_name, res["event_id"], plot=plot)

    def run_curation(
        self,
        config: dict,
        pod: BatchCPUInstanceType,
        models: Optional[dict] = None,
        output_tag: Optional[str] = None,
        resume_from_task_id: Optional[str] = None,
        plot: bool = True,
    ) -> None:
        """Run a CuratorKIT data-curation job on an AWS Batch CPU pod.

        Curation reads a source dataset (an uploaded Lexsi ``tag`` or a Hugging
        Face Hub dataset), runs the CuratorKIT pipeline (dedup, cleaning,
        schema/quality gates, optional generation), and writes the curated
        dataset back as a new tag plus downloadable export files.

        :param config: CuratorKIT configuration. Selects the source and every
            pipeline knob. Source is chosen via ``config["source_type"]``
            (``"tag"`` with ``config["tag"]``, or ``"huggingface"`` with
            ``config["hf_dataset"]``). Other common keys: ``generation_task``,
            ``dedup``, ``schema_gate``, ``hallucination_threshold``,
            ``reward_threshold``, ``export_formats``, ``max_samples_input``,
            ``max_samples_output``, ``enable_checkpoint``. Do not put API keys
            here — models are resolved server-side from ``models``.
        :param pod: Batch CPU pod size for the job (e.g. ``"small"``,
            ``"medium"``, ``"large"``). Curation is orchestration + API calls,
            so a CPU pod is correct; LLM inference runs on the selected models'
            own endpoints.
        :param models: Per-stage model selection mapping stage -> project model
            name, e.g. ``{"generator": "...", "judge": "...", "reward": "..."}``.
            The backend resolves each to its endpoint/key. Required when
            ``config["generation_task"]`` or any LLM gate is set.
        :param output_tag: Tag for the curated output dataset. Required; this
            value is injected into the config (the API reads
            ``config["output_tag"]``, no underscores allowed) and overrides any
            ``output_tag`` already present in ``config``.
        :param resume_from_task_id: Optional ``task_id`` of a previous failed or
            stopped run to resume from its checkpoints. The source run must have
            been started with ``enable_checkpoint``; source fields are locked to
            the original run server-side. Injected into the config, where the
            backend expects it.
        :param plot: When True (default), the job's live progress/metrics are
            plotted in notebook environments; when False, summaries are printed.
        :return: None. The ``event_id`` is printed as soon as the job is
            accepted (before the logs stream) and can be passed to
            :meth:`curation_status` to re-attach later.
        """
        payload_config = dict(config)
        if output_tag:
            payload_config["output_tag"] = output_tag
        if resume_from_task_id:
            payload_config["resume_from_task_id"] = str(resume_from_task_id)

        payload = {
            "project_name": self.project_name,
            "config": payload_config,
            "models": models or {},
            "output_tag": output_tag,
            "instance_type": pod,
        }
        res = self.api_client.post(RUN_CURATION_URI, payload)

        if not res["success"]:
            raise Exception(res.get("details", "Data Curation Failed"))

        event_id = res["event_id"]
        print(f"event_id: {event_id}")

        poll_events(self.api_client, self.project_name, event_id, plot=plot)

    def list_curation_runs(self) -> pd.DataFrame:
        """List all curation runs for this project.

        Each row includes the curation ID, status, submitted configuration,
        execution summary, message, and creation timestamp. Use ``task_id`` as
        the ``event_id`` for :meth:`curation_status` when inspecting a specific
        older run.
        """
        res = self.api_client.get(
            f"{LIST_CURATION_RUNS_URI}?project_name={self.project_name}"
        )
        if not res["success"]:
            raise Exception(res.get("details", "Failed to fetch curation runs"))

        return pd.DataFrame(res.get("details") or [])

    def curation_status(self, event_id: Optional[str] = None) -> None:
        """Re-attach to a curation job and stream its progress until it ends.

        The job runs server-side, so interrupting the polling started by
        :meth:`run_curation` does not stop it. Use this to pick the stream back
        up: pass the ``event_id`` from :meth:`run_curation`, or omit it to
        attach to the project's most recent curation job. A job that has already
        finished replays its logs and metrics in one shot.

        :param event_id: Curation event id. Defaults to the latest curation
            event for the project.
        :return: None. Raises if the job failed or no curation event was found.
        """
        if not event_id:
            res = self.api_client.post(
                FETCH_EVENTS,
                {"project_name": self.project_name, "task_name": ["curate_data"]},
            )
            if not res["success"]:
                raise Exception(res.get("details", "Failed to fetch curation events"))

            event_id = next(
                (event.get("_id") for event in (res.get("details") or [])), None
            )
            if not event_id:
                raise Exception("No curation job found for this project")

        poll_events(self.api_client, self.project_name, event_id)

    def stop_model_training(self, model_name: str) -> str:
        """Stop a running model-training job (fine-tuning, quantization, etc.).

        Locates the in-progress training/processing event for ``model_name`` (the
        generated model name, e.g. ``meta-llama-Llama-3.2-1B-rl-dpo_v3``, as
        listed by the model list / :meth:`model_metrics`), terminates the GPU
        server running it, and marks the job as terminated. Requires
        admin/manager access to the project.

        :param model_name: Name of the model whose training job to stop.
        :return: Confirmation message from the API.
        """
        res = self.api_client.post(
            FETCH_EVENTS,
            {
                "project_name": self.project_name,
                "task_name": ["fine_tune_model", "quantize_model", "prune_model"],
            },
        )
        if not res["success"]:
            raise Exception(res.get("details", "Failed to fetch training events"))

        event_id = next(
            (
                event.get("_id")
                for event in (res.get("details") or [])
                if (event.get("config") or {}).get("model_name") == model_name
                or (event.get("params") or {}).get("model_name") == model_name
            ),
            None,
        )
        if not event_id:
            raise Exception(f"No training job found for model '{model_name}'")

        res = self.api_client.post(STOP_EVENT_URI, payload={"event_id": event_id})
        if not res["success"]:
            raise Exception(res.get("details", "Failed to stop the training job"))
        return res.get("details")

    def remove_guardrail_from_model(self, model_name: str, apply_on: str = "input") -> str:
        """Remove a guardrail from a specific model.

        :param model_name: Name of the model to remove the guardrail from.
        :param apply_on: Whether the guardrail is applied on 'input' or 'output'.
        :return: Confirmation message from the API.
        """
        payload = {
            "project_name": self.project_name,
            "model_name": model_name,
            "apply_on": apply_on,
        }
        res = self.api_client.post(GUARDRAILS_REMOVE_FROM_MODEL, payload=payload)
        if not res["success"]:
            raise Exception(res.get("details", "Failed to remove guardrail from model"))
        return dict(res["details"])
    
    def model_logs(self, model_name: str, return_logs: Optional[bool] = False) -> str | None:
        """Fetch and return logs for a specific finetuned and quantized model.

        :param model_name: Name of the model to retrieve logs for.
        :param return_logs: Whether to return the logs as a string. If False, logs will be printed line by line. If True, logs will be returned as a single string.
        :return: Logs data as a string or None.
        """
        res = self.api_client.get(f"{MODEL_LOGS_URI}?project_name={self.project_name}&model_name={model_name}")
        if not res["success"]:
            raise Exception(res.get("details", "Failed to fetch model logs"))
        logs = res.get("details", "No logs found for the model").get("logs", "")
        if return_logs:
            return logs
        for line in logs.split("\n"):
            print(line)

    def logs(
        self,
        model_name: Optional[str] = None,
        task_id: Optional[str] = None,
        run_id: Optional[str] = None,
        return_logs: Optional[bool] = False,
    ) -> str | None:
        """Fetch logs for any long-running text task from the monitoring_text service.

        Pass the identifier you have — the task is fetched from the task queue
        and inferred from it:

        - ``pruning``, ``quantization``, ``finetuning`` → ``model_name``
        - ``curation`` → ``task_id``
        - ``evals``, ``benchmark`` → ``run_id`` (or the run's ``event_id``)

        :param model_name: Name of the model (pruning/quantization/finetuning).
        :param task_id: Curation task id.
        :param run_id: Run id for evals/benchmark.
        :param return_logs: When True, return the logs as a string. When False
            (default), print them line by line.
        :return: Logs as a string when ``return_logs`` is True, otherwise None.
        """
        params = {"project_name": self.project_name}
        if model_name:
            params["model_name"] = model_name
        if task_id:
            params["task_id"] = task_id
        if run_id:
            params["run_id"] = run_id
        res = self.api_client.get(f"{LOGS_URI}?{urlencode(params)}")
        if not res["success"]:
            raise Exception(res.get("details", "Failed to fetch logs"))

        details = res.get("details") or {}
        logs = details.get("logs", "No logs found") if isinstance(details, dict) else str(details)
        if return_logs:
            return logs
        for line in str(logs).split("\n"):
            print(line)

    def prune_model(
        self,
        model_name: str,
        node: DedicatedGPUNodeValues,
        region: Optional[str] = None,
        assets: Optional[dict] = None,
        config: Optional[dict] = None,
    ):
        payload  = {
            "project_name": self.project_name,
            "model_name": model_name,
            "assets": assets,
            "instance_type": node,
            "region": region
        }
        if config:
            payload.update({k: v for k, v in config.items() if v is not None})
        res = self.api_client.post(PRUNING_MODEL_URI, payload)
        
        if not res["success"]:
            raise Exception(res.get("details", "Model Pruning Failed"))
        
        poll_events(self.api_client, self.project_name, res["event_id"])
        
        
    def model_metrics(
        self,
        model_name: str,
        return_metrics: Optional[bool] = False,
        plot: bool = True,
    ) -> dict | None:
        """Fetch and plot the system and model metrics for a model.

        Mirrors :meth:`model_logs` but for metrics: it locates the model's job
        event (fine-tuning, quantization or pruning — inferred from the task
        queue via ``model_name``) and replays its metrics from the
        ``events/poll`` stream (the same source used for live metrics during
        training), then renders the system and model metric charts — one
        subplot per metric — in a notebook, or prints the final values
        otherwise.

        :param model_name: Name of the finetuned/quantized/pruned model to retrieve metrics for.
        :param return_metrics: When True, return the metrics dict for
            programmatic use. Defaults to False so notebooks show only the charts
            instead of also echoing the raw series.
        :param plot: When True (default), metrics are plotted in notebook
            environments; when False, raw metric summaries are printed instead
            even where plotting is possible.
        :return: dict with ``model_metrics`` and ``system_metrics`` series when
            ``return_metrics`` is True, otherwise None.
        """
        res = self.api_client.post(
            FETCH_EVENTS,
            {"project_name": self.project_name, "model_name": model_name},
        )
        if not res["success"]:
            raise Exception(res.get("details", "Failed to fetch model events"))

        # Events come back newest-first; match the finetuning event for this model.
        event_id = next(
            (
                event.get("_id")
                for event in (res.get("details") or [])
                if (event.get("config") or {}).get("model_name") == model_name
                or (event.get("params") or {}).get("model_name") == model_name
            ),
            None,
        )
        if not event_id:
            raise Exception(f"No training event found for model '{model_name}'")

        metrics = fetch_event_metrics(self.api_client, self.project_name, event_id, plot=plot)
        if return_metrics:
            return metrics

    def get_full_catalog(self) -> pd.DataFrame:
        """Return the full catalog of scorers, adapters, annotators, and guard profiles.

        :return: a DataFrame containing all catalog items with a 'type' column
        """
        res = self.api_client.get(CATALOG_URI)
        if not res["success"]:
            raise Exception(res.get("details"))
        details = res.get("details", {})
        dfs = [
            pd.DataFrame(items).assign(type=cat_type)
            for cat_type, items in details.items()
            if isinstance(items, list) and items
        ]
        return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()

    def get_scorers(self) -> pd.DataFrame:
        """Return a DataFrame listing all registered scorers.

        :return: a DataFrame containing scorer details
        """
        res = self.api_client.get(CATALOG_SCORERS_URI)
        if not res["success"]:
            raise Exception(res.get("details"))
        return pd.DataFrame(res.get("details"))

    def get_adapters(self) -> pd.DataFrame:
        """Return a DataFrame listing all registered adapters.

        :return: a DataFrame containing adapter details
        """
        res = self.api_client.get(CATALOG_ADAPTERS_URI)
        if not res["success"]:
            raise Exception(res.get("details"))
        return pd.DataFrame(res.get("details"))

    def get_annotators(self) -> pd.DataFrame:
        """Return a DataFrame listing all registered annotators.

        :return: a DataFrame containing annotator details
        """
        res = self.api_client.get(CATALOG_ANNOTATORS_URI)
        if not res["success"]:
            raise Exception(res.get("details"))
        return pd.DataFrame(res.get("details"))

    def get_guard_profiles(self) -> pd.DataFrame:
        """Return a DataFrame listing all available guard profiles.

        :return: a DataFrame containing guard profile details
        """
        res = self.api_client.get(CATALOG_GUARD_PROFILES_URI)
        if not res["success"]:
            raise Exception(res.get("details"))
        return pd.DataFrame(res.get("details"))

    def run_eval(
        self,
        config: dict,
        pod: str,
        samples: Optional[List[Dict[str, Any]]] = None,
        tag: Optional[str] = None,
        input_column: Optional[str] = None,
        target_column: Optional[str] = None,
        actual_output_column: Optional[str] = None,
        choices_column: Optional[str] = None,
        retrieval_context_column: Optional[str] = None,
        task_column: Optional[str] = None,
        adapter_file: Optional[Union[str, List[str]]] = None,
        annotator_file: Optional[Union[str, List[str]]] = None,
        custom_adapter_name: Optional[Union[str, List[str]]] = None,
        custom_annotator_name: Optional[Union[str, List[str]]] = None,
        adapter_files: Optional[Dict[str, str]] = None,
        annotator_files: Optional[Dict[str, str]] = None,
        scorer_file: Optional[Union[str, List[str]]] = None,
        custom_scorer_name: Optional[Union[str, List[str]]] = None,
        scorer_files: Optional[Dict[str, str]] = None,
        force_new_run: bool = False,
        red_team: Optional[dict] = None,
    ) -> dict:
        """Start an evaluation run. Waits and returns run_id, event_id, status, and existing_run.

        :param config: Evaluation configuration dictionary.
            ``model_name`` may be a single string **or a list of strings** —
            when a list is given the API creates one run per model and returns
            a list of results.
            ``config["run_config"]["fail_on_generate_error"]`` defaults to ``True``:
            failed generations are stored per-sample and the run is marked failed.
            Set it to ``False`` to finish the run as ``completed`` instead.
        :param pod: The pod type for evaluation
        :param samples: Optional list of sample dictionaries for evaluation
        :param adapter_files: Map registered adapter names to local Python file paths.
            Uploaded custom adapters run separately when adapter is omitted or "custom".
            Use config["adapters"] for per-custom-adapter params; built-in adapter stays single.
        :param annotator_files: Map annotator names to Python paths. Set names and
            per-annotator params in config["annotators"].
        :param adapter_file: A local Python path or list of paths, paired with custom_adapter_name.
        :param annotator_file: A local Python path or list of paths, paired with custom_annotator_name.
        :param custom_adapter_name: Adapter name or list of names, in the same order as adapter_file.
        :param custom_annotator_name: Annotator name or list of names, in the same order as annotator_file.
        :param scorer_file: Python file or list of files defining AuditKit metrics or decorated scorers.
        :param custom_scorer_name: Scorer name or matching ordered list of names.
        :param scorer_files: Alternative map of scorer names to local Python paths.
        :param force_new_run: Skip fingerprint dedup and guarantee a fresh run_id,
            even when config, samples and scorers are identical to a previous run.
        :param red_team: Also red team the model: a ``red_team`` block (cases, methods, judge, budget). It is checked
            first, so a bad block starts nothing. With no samples or tag the call starts the red-team run only; its
            run id and part event ids come back under ``details.red_team`` and are waited for here.
        :return: dict with run_id, event_id, status, and existing_run
        """
        if not isinstance(config.get("config_name"), str) or not config["config_name"].strip():
            raise ValueError("config_name is required")
        from pathlib import Path
        payload = {**config, "compute": {"pod": pod}, "project_name": self.project_name}
        if red_team is not None:
            payload["red_team"] = red_team
        if force_new_run:
            run_config = dict(payload.get("run_config") or {})
            run_config["force"] = True
            run_config["run_nonce"] = uuid4().hex
            payload["run_config"] = run_config
        component_uploads = []
        for field, paths, name_key, names in (
            ("adapter_file", adapter_file, "custom_adapter_name", custom_adapter_name),
            ("annotator_file", annotator_file, "custom_annotator_name", custom_annotator_name),
            ("scorer_file", scorer_file, "custom_scorer_name", custom_scorer_name),
        ):
            if paths is None:
                if names is not None:
                    raise ValueError(f"{name_key} requires {field}")
                continue
            paths = paths if isinstance(paths, list) else [paths]
            if not paths:
                raise ValueError(f"{field} must not be empty")
            names = ([Path(path).stem for path in paths] if names is None
                     else names if isinstance(names, list) else [names])
            if len(names) != len(paths):
                raise ValueError(f"{name_key} and {field} must have the same length")
            if any(not isinstance(name, str) or not name.strip() for name in names):
                raise ValueError(f"{name_key} must contain non-empty names")
            if len(set(names)) != len(names):
                raise ValueError(f"{name_key} must contain unique names")
            payload[name_key] = names if len(names) > 1 else names[0]
            component_uploads.extend((field, path) for path in paths)
        if samples is not None:
            payload["samples"] = samples
        if tag:
            payload["tag"] = tag
        if input_column:
            payload["input_column"] = input_column
        if target_column:
            payload["target_column"] = target_column
        if actual_output_column:
            payload["actual_output_column"] = actual_output_column
        if choices_column:
            payload["choices_column"] = choices_column
        if retrieval_context_column:
            payload["retrieval_context_column"] = retrieval_context_column
        if task_column:
            payload["task_column"] = task_column

        _validate_sample_fields(
            samples,
            input_column=input_column,
            target_column=target_column,
            actual_output_column=actual_output_column,
        )

        file_paths = {}

        for key, paths in (("adapter_files", adapter_files), ("annotator_files", annotator_files), ("scorer_files", scorer_files)):
            if paths:
                payload[key] = {}
                for index, (name, path) in enumerate(paths.items()):
                    field = f"{key}_{index}"
                    payload[key][name] = field
                    file_paths[field] = path

        if file_paths or component_uploads:
            from contextlib import ExitStack
            if "data" in file_paths:
                raise ValueError("data is reserved for the JSON configuration")
            with ExitStack() as stack:
                files = [("data", (None, json.dumps(payload)))]
                for field, path in [*component_uploads, *file_paths.items()]:
                    files.append((field, (Path(path).name, stack.enter_context(open(path, "rb")), "text/x-python")))
                if len({field for field, _ in files}) == len(files):
                    files = dict(files)
                res = self.api_client.file(EVALS_RUN_URI, files)
        else:
            res = self.api_client.post(EVALS_RUN_URI, payload=payload)
        if not res["success"]:
            raise Exception(res.get("details"))
        if res.get("details", {}).get("existing_run", False):
            return res
        if res.get("details", {}).get("event_id"):
            poll_events(
                api_client=self.api_client,
                project_name=self.project_name,
                event_id=res.get("details", {}).get("event_id"),
            )
        if red_team is not None:
            started = (res.get("details") or {}).get("red_team") or {}
            if started.get("success") is False:
                raise Exception(f"Red team did not start: {started.get('details')}")
            for part in started.get("parts") or []:
                if part.get("event_id"):
                    poll_events(api_client=self.api_client, project_name=self.project_name, event_id=part["event_id"])

    def run_benchmark(
        self,
        config: dict,
        config_name: str,
        pod: Optional[str] = None,
        model_name: Optional[str] = None,
    ) -> dict:
        """Start a benchmark run using lm-eval. Waits and returns run_id, event_id, status, and existing_run.

        :param config: dict with task, num_fewshot, limit, etc. task accepts a
            string or list of benchmark names. The backend executes each task
            sequentially using the same parameters and stores separate results.
        :param pod: CPU custom server name from the compute registry.
        :param model_name: Model name registered in the project
        :param config_name: Required label for the run.
        :return: dict with run_id, event_id, status, and existing_run
        """
        if not model_name:
            raise ValueError("model_name is required")
        if not isinstance(config_name, str) or not config_name.strip():
            raise ValueError("config_name is required")
        payload = {
            **config,
            "model_name": model_name,
            "project_name": self.project_name,
            "compute": {
                "pod": pod
            }
        }
        if config_name:
            payload["config_name"] = config_name
        res = self.api_client.post(BENCHMARKS_RUN_URI, payload=payload)
        if not res["success"]:
            raise Exception(res.get("details"))
        if res.get("details", {}).get("existing_run", False):
            return res
        poll_events(
            api_client=self.api_client,
            project_name=self.project_name,
            event_id=res.get("details", {}).get("event_id"),
        )

    def update_config_settings(
        self,
        config: dict,
        pod: Optional[str] = None,
        samples: Optional[List[Dict[str, Any]]] = None,
    ) -> dict:
        """Update supplied settings and rerun; omitted fields retain saved values."""
        if not isinstance(config.get("config_name"), str) or not config["config_name"].strip():
            raise ValueError("config_name is required")
        if pod is not None and (not isinstance(pod, str) or not pod.strip() or pod.strip().lower() == "local"):
            raise ValueError("pod must be a valid compute node; local is not supported")
        payload = {**config, "project_name": self.project_name}
        if pod is not None:
            payload["compute"] = {"pod": pod}
        if samples is not None:
            payload["samples"] = samples
        res = self.api_client.put(EVALS_SETTINGS_URI, payload=payload)
        if not res["success"]:
            raise Exception(res.get("details"))
        poll_events(api_client=self.api_client, project_name=self.project_name, event_id=res.get("details", {}).get("event_id"))

    def rerun_config(self, config_name: str, pod: str, run_type: Optional[str] = None) -> dict:
        """Rerun all saved runs and poll the last submitted event; the API detects the type. A config that has a
        red-team run is red-teamed again too, and that run is waited for."""
        if not isinstance(pod, str) or not pod.strip() or pod.strip().lower() == "local":
            raise ValueError("pod must be a valid compute node; local is not supported")
        if run_type is None:
            run_type = "eval"  # The API resolves the saved config type.
        if run_type not in {"eval", "benchmark"}:
            raise ValueError("run_type must be 'eval' or 'benchmark'")
        uri = EVALS_RUN_ALL_URI if run_type == "eval" else BENCHMARKS_RUN_ALL_URI
        res = self.api_client.post(uri, payload={
            "project_name": self.project_name,
            "config_name": config_name,
            "compute": {"pod": pod},
        })
        if not res["success"]:
            raise Exception(res.get("details"))
        details = res.get("details") or {}
        runs = details.get("runs", [])
        if runs:
            event_id = (runs[-1].get("details") or {}).get("event_id")
            if event_id:
                poll_events(api_client=self.api_client, project_name=self.project_name, event_id=event_id)
        red = details.get("red_team")
        if isinstance(red, dict) and red.get("success") is False:
            raise Exception(f"Red team did not start: {red.get('details')}")
        for part in (red or {}).get("parts") or []:
            if part.get("event_id") and not part.get("error"):
                poll_events(api_client=self.api_client, project_name=self.project_name, event_id=part["event_id"])

    def rejudge_config(
        self,
        config_name: str,
        scorers: Optional[list] = None,
        model_name: Optional[Union[str, List[str]]] = None,
        pod: Optional[str] = None,
        annotators: Optional[list] = None,
        extract_with: Optional[str] = None,
        execution_mode: Optional[str] = None,
        adapter: Optional[str] = None,
        adapter_params: Optional[dict] = None,
        run_config: Optional[dict] = None,
        red_team: Optional[dict] = None,
    ) -> dict:
        """Re-run an eval with different scorers and/or a different model.

        Calls ``POST /evals/rejudge``. Finds the latest run under the given
        config_name, loads its predictions, and re-runs the evaluation pipeline
        with the supplied scorers. When *model_name* is given the model-under-test
        is replaced and outputs are regenerated; otherwise the original predictions
        are re-scored in precomputed mode.

        :param config_name: Config name to rejudge. The latest run under this config is used as source.
        :param scorers: New list of scorer names/dicts (required unless only ``red_team`` is re-scored).
        :param model_name: Optional new model name (str) or list of model names.
        :param pod: Compute pod override (required for a red-team-only re-score).
        :param annotators: Optional new annotators list.
        :param extract_with: Optional extract_with value.
        :param execution_mode: Override execution_mode ("precomputed" | "generate").
        :param adapter: Override adapter name.
        :param workspace_name: Optional workspace scope for the source run.
        :param red_team: Also re-score a red-team run with another judge: ``{"judge": {...}}``. The run is the latest
            red-team run named ``config_name`` (or name it with ``"run_id"``). With no ``scorers`` only the red-team
            run is re-scored, using the stored replies (the target is not called).
        :return: dict with run_id from the new evaluation. With ``red_team`` the service response, whose
            ``details.red_team.run_id`` is the new red-team run (it runs on its own; it is not waited for).
        """
        payload: Dict[str, Any] = {
            "project_name": self.project_name,
            "config_name": config_name,
            "scorers": scorers or [],
        }
        if red_team is not None:
            payload["red_team"] = red_team
        if model_name is not None:
            payload["model_name"] = model_name
        if pod:
            payload["compute"] = {"pod": pod}
        if annotators is not None:
            payload["annotators"] = annotators
        if extract_with is not None:
            payload["extract_with"] = extract_with
        if execution_mode is not None:
            payload["execution_mode"] = execution_mode
        if adapter is not None:
            payload["adapter"] = adapter
        if adapter_params is not None:
            payload["adapter_params"] = adapter_params
        if run_config is not None:
            payload["run_config"] = run_config
        res = self.api_client.post(EVALS_REJUDGE_URI, payload=payload)
        if not res["success"]:
            raise Exception(res.get("details"))
        if res.get("details", {}).get("existing_run", False):
            return res
        if res.get("details", {}).get("event_id"):
            poll_events(
                api_client=self.api_client,
                project_name=self.project_name,
                event_id=res.get("details", {}).get("event_id"),
            )
        if red_team is not None:
            started = (res.get("details") or {}).get("red_team") or {}
            if started.get("success") is False:
                raise Exception(f"Red-team re-score did not start: {started.get('details')}")
            return res

    def add_model_to_config(self, config_name: str, model_name: Union[str, List[str]], pod: str, tag: Optional[str] = None) -> dict:
        """'+ Add model' — run a new model on the latest run for a config_name.

        Calls ``POST /evals/add-model``. Fetches the source run's samples and
        config, then launches a fresh evaluation with the new model.

        :param config_name: Config name to re-run. The latest run under this config is used as source.
        :param model_name: New model name (str) or list of model names.
        :param pod: Compute pod type.
        :param tag: Optional project data tag the new run scores. Defaults to the source run's tag.
        :return: nothing. It waits for the new run (and the red-team run, when the config has one) to finish, and
            raises if the red team was refused.
        """
        payload: Dict[str, Any] = {
            "project_name": self.project_name,
            "config_name": config_name,
            "model_name": model_name,
            "pod": pod,
        }
        if tag:
            payload["tag"] = tag
        res = self.api_client.post(EVALS_ADD_MODEL_URI, payload=payload)
        if not res["success"]:
            raise Exception(res.get("details"))
        details = res.get("details") or {}
        if details.get("existing_run", False):
            return res
        red = details.get("red_team")
        red_runs = [] if red is None else (red if isinstance(red, list) else [red])
        refused = [r.get("details") for r in red_runs if isinstance(r, dict) and r.get("success") is False]
        if details.get("event_id"):
            poll_events(
                api_client=self.api_client,
                project_name=self.project_name,
                event_id=details["event_id"],
            )
        if refused:
            raise Exception(f"Red team did not start: {refused}")
        for run in red_runs:
            for part in (run or {}).get("parts") or []:
                if part.get("event_id") and not part.get("error"):
                    poll_events(api_client=self.api_client, project_name=self.project_name, event_id=part["event_id"])

    def list_evals(self, page: Optional[int] = 1) -> pd.DataFrame:
        """List all saved eval configurations for this project.
        :param page: Optional page number for pagination.
        :return: DataFrame of saved configs with run counts and pagination info.
        """
        res = self.api_client.get(f"{EVALS_CONFIGS_URI}?project_name={self.project_name}&page={page}")
        if not res["success"]:
            raise Exception(res.get("details"))

        details = res.get("details")
        if isinstance(details, dict):
            configs = details.get("configs") or []
            curr_page = details.get("page", page)
            total_page = details.get("total_page", details.get("total_pages"))
        elif isinstance(details, list):
            configs = details
            curr_page = page
            total_page = 1
        else:
            configs = []
            curr_page = page
            total_page = None

        rows = []
        for cfg in configs:
            if isinstance(cfg, dict):
                rows.append({
                    "page": curr_page,
                    "total_page": total_page,
                    "config_name": cfg.get("config_name"),
                    "type": cfg.get("type"),
                    "config": cfg,
                })

        return pd.DataFrame(rows, columns=["page", "total_page", "config_name", "type", "config"])

    def validate_eval_config(
        self,
        config: dict,
        samples: Optional[list] = [],
        tag: Optional[str] = None,
        input_column: Optional[str] = None,
        target_column: Optional[str] = None,
        actual_output_column: Optional[str] = None,
        choices_column: Optional[str] = None,
        retrieval_context_column: Optional[str] = None,
        task_column: Optional[str] = None,
        red_team: Optional[dict] = None,
        pod: Optional[str] = None,
    ) -> dict:
        """Validate an evaluation configuration without running it.

        :param config: Evaluation configuration dictionary to validate
        :param samples: List of sample dictionaries for validation
        :param tag: Optional tag to associate with the evaluation
        :param input_column: Optional input column name from the dataset
        :param target_column: Optional target column name from the dataset
        :param actual_output_column: Optional actual output column name from the dataset
        :param choices_column: Optional choices column name from the dataset
        :param retrieval_context_column: Optional retrieval context column name from the dataset
        :param task_column: Optional task column name from the dataset
        :param red_team: Optional ``red_team`` block to check too (cases, methods, judge, budget); no model is called
        :param pod: Compute pod, as for ``run_eval``. A ``red_team`` block needs one (here or in ``config["compute"]``).
        :return: validation results including warnings
        """
        payload = {**config, "project_name": self.project_name, "samples": samples}
        if pod:
            payload["compute"] = {**(config.get("compute") or {}), "pod": pod}
        if red_team is not None:
            payload["red_team"] = red_team
        if tag:
            payload["tag"] = tag
        if input_column:
            payload["input_column"] = input_column
        if target_column:
            payload["target_column"] = target_column
        if actual_output_column:
            payload["actual_output_column"] = actual_output_column
        if choices_column:
            payload["choices_column"] = choices_column
        if retrieval_context_column:
            payload["retrieval_context_column"] = retrieval_context_column
        if task_column:
            payload["task_column"] = task_column
        res = self.api_client.post(EVALS_VALIDATE_URI, payload=payload)
        if not res["success"]:
            raise Exception(res.get("details"))
        return res.get("details")

    def list_runs(self, config_name: str, page: Optional[int] = 1) -> pd.DataFrame:
        """Return a DataFrame listing all evaluation runs for this project.

        :param config_name: only return runs with this config_name label.
        :param page: Optional page number for pagination.   
        :return: a DataFrame containing run summaries (run_id, config_name, model_spec, headline, etc.)
        """
        params = f"project_name={self.project_name}&page={page}"
        if config_name:
            params += f"&config_name={config_name}"
        res = self.api_client.get(f"{RUNS_URI}?{params}")
        if not res["success"]:
            raise Exception(res.get("details"))

        details = res.get("details")
        if isinstance(details, dict):
            runs = details.get("runs") or []
            curr_page = details.get("page", page)
            total_page = details.get("total_page", details.get("total_pages"))
        elif isinstance(details, list):
            runs = details
            curr_page = page
            total_page = 1
        else:
            runs = []
            curr_page = page
            total_page = None

        rows = []
        for run in runs:
            if isinstance(run, dict):
                rows.append({
                    "page": curr_page,
                    "total_page": total_page,
                    "run_id": run.get("run_id"),
                    "run_details": run,
                })

        return pd.DataFrame(rows, columns=["page", "total_page", "run_id", "run_details"])

    def get_config(self, config_name: str) -> dict:
        """Get the latest run for a given config_name.

        :param config_name: The config name to fetch.
        :return: dict with the latest run details.
        """
        params = f"project_name={self.project_name}&config_name={config_name}"
        res = self.api_client.get(f"{EVALS_CONFIG_URI}?{params}")
        if not res["success"]:
            raise Exception(res.get("details"))
        return res.get("details")

    def get_run_status(self, event_id: str) -> dict:
        """Poll the status of a long-running evaluation job.

        :param event_id: The event ID returned by run_eval
        :return: status information including progress and logs
        """
        res = self.api_client.get(f"{RUNS_STATUS_URI}/{event_id}")
        if not res["success"]:
            raise Exception(res.get("details"))
        return res.get("details")

    def get_run(self, run_id: str, include_unsigned: bool = False) -> dict:
        """Get a run; full=True includes raw stats.values for AuditKit reconstruction.

        include_predictions=False omits the answer rows. Supply config_name when
        the same run content exists in multiple configurations.

        For a red-team run (``execution_mode == "redteam"``) the result is the red-team detail. A method the
        faithfulness ledger has not signed, such as the ``direct_request`` baseline, shows ``asr`` and ``ci_*`` as
        ``"withheld"`` by design; ``string_match_asr`` is still given. Admins and managers can pass
        ``include_unsigned=True`` to see those numbers, marked ``unsigned``.
        """
        params = {
            "project_name": self.project_name, 
            "include_predictions": True,
            "full": True
        }
        if include_unsigned:
            params["include_unsigned"] = True
        res = self.api_client.get(f"{RUNS_URI}/{run_id}?{urlencode(params)}")
        if not res["success"]:
            raise Exception(res.get("details"))
        return res.get("details")

    def get_run_predictions(
        self,
        run_id: str,
        correct: Optional[bool] = None,
        offset: int = 0,
        limit: int = 100,
    ) -> dict:
        """Return paginated predictions/answers for a specific run.

        Each row carries the server's current fields (``prompt`` / ``expected``,
        per-scorer values in ``metadata.scores``) plus the legacy aliases
        ``input`` / ``target`` / ``actual_output`` and a ``scores`` dict, so
        notebooks written against the earlier response keep working. Failed or
        empty generations also expose top-level ``error`` / ``status`` /
        ``empty`` / ``finish_reason`` fields.

        :param run_id: The unique identifier of the run
        :param correct: Optional filter for correct/incorrect predictions
        :param offset: Pagination offset
        :param limit: Maximum number of predictions to return
        :return: paginated predictions data
        """
        params = f"project_name={self.project_name}&offset={offset}&limit={limit}"
        if correct is not None:
            params += f"&correct={str(correct).lower()}"
        res = self.api_client.get(f"{RUNS_URI}/{run_id}/predictions?{params}")
        if not res["success"]:
            raise Exception(res.get("details"))
        details = res.get("details")
        if isinstance(details, dict) and isinstance(details.get("predictions"), list):
            details = {
                **details,
                "predictions": [
                    _with_legacy_prediction_fields(row)
                    for row in details["predictions"]
                ],
            }
        return details

    def run_comparison(
        self,
        run_ids: Optional[list] = None,
        metric: Optional[str] = None,
        red_team: Optional[dict] = None,
    ) -> dict:
        """Compare multiple runs — pairwise or leaderboard.

        All runs must share the same config_name. The config_name is auto-detected
        from the runs and used to store the comparison.

        - **2 run_ids**: returns pairwise comparison (deltas, grade, retention, significance).
        - **3+ run_ids**: returns a leaderboard sorted by *metric* (or the first headline metric).

        :param run_ids: List of run_ids to compare (at least 2).
        :param metric: Optional metric name to sort the leaderboard by.
        :param red_team: Also compare red-team runs: ``{"run_ids": [...], "factor": "method"|"target"|"run",
            "ref": ..., "pair_on": "case_id"}``. The answer is under ``details["red_team"]``. ``run_ids`` may be
            left out to compare red-team runs only.
        :return: comparison results or leaderboard.
        """
        if run_ids is not None or red_team is None:
            if not run_ids or len(run_ids) < 2:
                raise ValueError("At least 2 run_ids are required.")
        payload = {"project_name": self.project_name}
        if run_ids:
            payload["run_ids"] = run_ids
        if red_team is not None:
            payload["red_team"] = red_team
        if metric:
            payload["metric"] = metric
        res = self.api_client.post(COMPARE_URI, payload=payload)
        if not res["success"]:
            raise Exception(res.get("details"))
        return res.get("details")

    def list_comparisons(self, config_name: Optional[str] = None) -> pd.DataFrame:
        """Return a DataFrame listing all saved comparisons for this project.

        :param config_name: Optional config_name to filter comparisons.
        :return: a DataFrame containing comparison summaries with headline metrics.
        """
        params = f"project_name={self.project_name}"
        if config_name:
            params += f"&config_name={config_name}"
        res = self.api_client.get(f"{COMPARE_URI}?{params}")
        if not res["success"]:
            raise Exception(res.get("details"))
        return pd.DataFrame(res.get("details"))

    def get_comparison(self, comparison_id: str) -> dict:
        """Get full comparison result including leaderboard or pairwise deltas.

        :param comparison_id: The comparison ID from run_comparison or list_comparisons.
        :return: dict with full comparison result.
        """
        params = f"project_name={self.project_name}"
        res = self.api_client.get(f"{COMPARE_URI}/{comparison_id}?{params}")
        if not res["success"]:
            raise Exception(res.get("details"))
        return res.get("details")

    def available_benchmarks(self) -> pd.DataFrame:
        """Return a DataFrame listing all available benchmark tasks.

        :return: a DataFrame containing benchmark task details
        """
        res = self.api_client.get(BENCHMARKS_URI)
        if not res["success"]:
            raise Exception(res.get("details"))
        return pd.DataFrame(res.get("details"))


class CaseText(BaseModel):
    """Explainability view for text-based cases. Supports token-level importance, attention visualization, and LLM output analysis.

    ``prompt`` and ``output`` are returned exactly as the platform stored them:
    plain strings for cases recorded from explainable inference, and a chat message
    list / raw response object for cases recorded by ``chat_completion`` on a
    Lexsi-served model. Use ``prompt_text`` and ``output_text`` to read both shapes
    as plain strings.
    """

    model_name: str
    status: str
    prompt: Union[str, List[Dict[str, Any]]]
    output: Union[str, Dict[str, Any], List[Dict[str, Any]]]
    explainability: Optional[Dict] = {}
    audit_trail: Optional[Dict] = {}

    def prompt_text(self) -> str:
        """Get the prompt as a plain string, whatever shape the case was recorded in."""
        if isinstance(self.prompt, str):
            return self.prompt
        if isinstance(self.prompt, list):
            parts = []
            for message in self.prompt:
                if isinstance(message, dict) and message.get("content") is not None:
                    role = message.get("role")
                    part = str(message["content"])
                    parts.append(f"{role}: {part}" if role is not None else part)
                else:
                    parts.append(str(message))
            return "\n".join(parts)
        return str(self.prompt)

    def output_text(self) -> str:
        """Get the model output as a plain string, whatever shape the case was recorded in."""
        if isinstance(self.output, str):
            return self.output
        if isinstance(self.output, dict):
            choices = self.output.get("choices") or []
            if choices and isinstance(choices[0], dict):
                message = choices[0].get("message") or {}
                content = message.get("content")
                if content is not None:
                    return str(content)
                completion = choices[0].get("text")
                if completion is not None:
                    return str(completion)
        if isinstance(self.output, list):
            return "\n".join(str(item) for item in self.output)
        return str(self.output)

    def xai_raw_data(self) -> pd.DataFrame:
        """Return the raw data used for the case as a DataFrame, with feature names and values.

        :return: raw data dataframe
        """
        raw_data_df = (
            pd.DataFrame([self.explainability.get("feature_importance", {})])
            .transpose()
            .reset_index()
            .rename(columns={"index": "Feature", 0: "Value"})
            .sort_values(by="Value", ascending=False)
        )
        return raw_data_df

    def xai_feature_importance(self):
        """Plots Feature Importance chart
        Encapsulates a small unit of SDK logic and returns the computed result."""
        fig = go.Figure()
        feature_importance = self.explainability.get("feature_importance", {})

        if not feature_importance:
            return "No Feature Importance for the case"
        raw_data_df = (
            pd.DataFrame([feature_importance])
            .transpose()
            .reset_index()
            .rename(columns={"index": "Feature", 0: "Value"})
            .sort_values(by="Value", ascending=False)
        )
        fig.add_trace(
            go.Bar(x=raw_data_df["Value"], y=raw_data_df["Feature"], orientation="h")
        )
        fig.update_layout(
            barmode="relative",
            height=max(400, len(raw_data_df) * 20),
            width=800,
            yaxis=dict(
                autorange="reversed",
                tickmode="array",
                tickvals=list(raw_data_df["Feature"]),
                ticktext=list(raw_data_df["Feature"]),
                tickfont=dict(size=10),
            ),
            bargap=0.01,
            margin=dict(l=150, r=20, t=30, b=30),
            legend_orientation="h",
            legend_x=0.1,
            legend_y=0.5,
        )

        fig.show(config={"displaylogo": False})

    def network_graph(self):
        """Decode and return a base64-encoded network graph image.
        Encapsulates a small unit of SDK logic and returns the computed result."""
        network_graph_data = self.explainability.get("network_graph", {})
        if not network_graph_data:
            return "No Network graph found for this case"
        base64_str = network_graph_data
        try:
            img_bytes = base64.b64decode(base64_str)
            svg_str = img_bytes.decode("utf-8")
            display(SVG(svg_str))
        except Exception as e:
            print(f"Error decoding base64 image: {e}")
            return None

    def token_attribution_graph(self):
        """Decode and return a base64-encoded token attribution graph.
        Encapsulates a small unit of SDK logic and returns the computed result."""
        relevance_data = self.explainability.get("relevance", {})
        if not relevance_data:
            return "No Token Attribution graph found for this case"
        base64_str = relevance_data
        try:
            img_bytes = base64.b64decode(base64_str)
            image = Image.open(BytesIO(img_bytes))
            return image
        except Exception as e:
            print(f"Error decoding base64 image: {e}")
            return None

    def audit(self):
        """Return audit details for the text case.
        Encapsulates a small unit of SDK logic and returns the computed result."""
        return self.audit_trail
